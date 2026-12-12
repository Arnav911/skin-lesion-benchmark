"""Per-cohort metadata loaders -> unified manifest rows.

Column names below are the ones each source is documented to ship. They must be confirmed against
the actual downloaded files; a loader fails with the real column list if none of its candidates match.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .labels import harmonise
from .schema import MANIFEST_COLUMNS, assign_groups, fst_group

log = logging.getLogger(__name__)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CohortSpec:
    name: str
    modality: str
    metadata_globs: tuple[str, ...]
    image_id: tuple[str, ...]
    patient_id: tuple[str, ...] = ()
    lesion_id: tuple[str, ...] = ()
    fitzpatrick: tuple[str, ...] = ()
    source: tuple[str, ...] = ()


SPECS: dict[str, CohortSpec] = {s.name: s for s in [
    CohortSpec("ham10000", "dermoscopic", ("**/HAM10000_metadata*",), ("image_id",),
               lesion_id=("lesion_id",), source=("dataset",)),
    CohortSpec("bcn20000", "dermoscopic", ("**/bcn*.csv", "**/metadata.csv"),
               ("isic_id", "bcn_filename", "image", "image_id"),
               patient_id=("patient_id",), lesion_id=("lesion_id",)),
    CohortSpec("isic2020", "dermoscopic", ("**/train.csv", "**/ISIC_2020_Training_GroundTruth*.csv"),
               ("image_name", "isic_id"), patient_id=("patient_id",)),
    CohortSpec("pad_ufes_20", "smartphone", ("**/metadata.csv",), ("img_id",),
               patient_id=("patient_id",), lesion_id=("lesion_id",),
               fitzpatrick=("fitspatrick", "fitzpatrick")),
    CohortSpec("ddi", "clinical", ("**/ddi_metadata.csv",), ("DDI_file",), fitzpatrick=("skin_tone",)),
    CohortSpec("fitzpatrick17k", "clinical", ("**/fitzpatrick17k.csv",), ("md5hash",),
               fitzpatrick=("fitzpatrick_scale", "fitzpatrick")),
]}


def _pick(df: pd.DataFrame, cands: tuple[str, ...], cohort: str, required: bool = False) -> str | None:
    for c in cands:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"{cohort}: none of {cands} in columns {list(df.columns)}")
    return None


def find_metadata(cohort_dir: Path, spec: CohortSpec) -> Path:
    for g in spec.metadata_globs:
        hits = sorted(p for p in cohort_dir.glob(g) if p.is_file())
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise FileNotFoundError(f"{spec.name}: several metadata files match {g}: {hits}")
    raise FileNotFoundError(f"{spec.name}: no metadata file matching {spec.metadata_globs} in {cohort_dir}")


def index_images(cohort_dir: Path) -> dict[str, Path]:
    """Map file stem -> path for every image under cohort_dir."""
    idx: dict[str, Path] = {}
    for p in cohort_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."):
            idx.setdefault(p.stem, p)
    return idx


def load_cohort(name: str, raw_dir: Path, label_cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict]:
    """Load one cohort into manifest rows. Returns (rows, report)."""
    spec = SPECS[name]
    cdir = raw_dir / name
    meta_path = find_metadata(cdir, spec)
    meta = pd.read_csv(meta_path)
    meta = harmonise(meta, name, label_cfg)

    id_col = _pick(meta, spec.image_id, name, required=True)
    native = meta[id_col].astype(str).map(lambda s: Path(s).stem)
    images = index_images(cdir)

    def col(cands):
        c = _pick(meta, cands, name)
        return meta[c].astype(str).where(meta[c].notna(), None) if c else pd.Series([None] * len(meta))

    rows = pd.DataFrame({
        "image_id": name + ":" + native,
        "cohort": name,
        "modality": spec.modality,
        "path": [str(images[s]) if s in images else None for s in native],
        "diagnosis": meta["diagnosis"].to_numpy(),
        "malignant": meta["malignant"].to_numpy(),
        "melanoma": meta["melanoma"].to_numpy(),
        "patient_id": col(spec.patient_id).to_numpy(),
        "lesion_id": col(spec.lesion_id).to_numpy(),
        "fitzpatrick": col(spec.fitzpatrick).to_numpy(),
        "source": col(spec.source).to_numpy(),
    })
    rows["fst_group"] = [fst_group(v, name) for v in rows["fitzpatrick"]]

    report = {
        "metadata_file": str(meta_path),
        "rows_in_metadata": len(rows),
        "excluded_by_label": int(rows["malignant"].isna().sum()),
        "missing_image_file": int(rows["path"].isna().sum()),
        "duplicate_ids": int(rows["image_id"].duplicated().sum()),
    }
    rows = rows[rows["malignant"].notna() & rows["path"].notna()]
    rows = rows.drop_duplicates("image_id")
    rows["malignant"] = rows["malignant"].astype(int)
    rows = assign_groups(rows)
    report.update({
        "rows_kept": len(rows),
        "malignant": int(rows["malignant"].sum()),
        "melanoma": int(rows["melanoma"].sum()),
        "groups": int(rows["group_id"].nunique()),
        "group_source": rows["group_source"].value_counts().to_dict(),
        "fst_group": rows["fst_group"].value_counts().to_dict(),
    })
    if report["missing_image_file"]:
        log.warning("%s: %d metadata rows have no image file", name, report["missing_image_file"])
    return rows[MANIFEST_COLUMNS].reset_index(drop=True), report
