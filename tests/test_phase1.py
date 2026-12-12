"""Phase 1 pipeline on synthetic cohorts: labels, loaders, duplicate audit, grouped splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skinbench.audit.duplicates import duplicate_pairs, hash_images, near_pairs, split_groups
from skinbench.audit.source_features import SOURCE_FEATURES, source_features
from skinbench.data.cohorts import load_cohort
from skinbench.data.labels import UnmappedDiagnosisError, harmonise
from skinbench.data.schema import validate_manifest
from skinbench.data.splits import check_no_group_leakage, loso, nested_grouped_cv
from skinbench.utils.config import load_yaml

LABELS = load_yaml("configs/labels.yaml")


def _img(path, seed):
    rng = np.random.default_rng(seed)
    # smooth random field so perceptual hashes of different seeds differ clearly
    small = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(small).resize((128, 128), Image.BILINEAR).save(path)


@pytest.fixture
def raw(tmp_path):
    rng = np.random.default_rng(0)
    # HAM10000: 60 lesions x 2 images, lesion_id groups
    d = tmp_path / "ham10000" / "images"; d.mkdir(parents=True)
    rows = []
    dx = ["nv", "mel", "bkl", "bcc", "akiec", "df"]
    for les in range(60):
        lab = dx[les % len(dx)]
        for k in range(2):
            iid = f"ISIC_{les:03d}{k}"
            _img(d / f"{iid}.jpg", 1000 + les * 10 + k)
            rows.append({"lesion_id": f"HAM_{les:03d}", "image_id": iid, "dx": lab, "dataset": "vidir_modern"})
    # within-cohort duplicate across two lesions (should be merged into one split group)
    Image.open(d / "ISIC_0000.jpg").save(d / "ISIC_0010.jpg")
    pd.DataFrame(rows).to_csv(tmp_path / "ham10000" / "HAM10000_metadata.csv", index=False)

    # PAD-UFES-20: 40 patients x 2 images, patient groups, Fitzpatrick
    d = tmp_path / "pad_ufes_20" / "imgs"; d.mkdir(parents=True)
    rows = []
    for pat in range(40):
        for k in range(2):
            iid = f"PAT_{pat}_{k}.png"
            _img(d / iid, 5000 + pat * 10 + k)
            rows.append({"patient_id": f"PAT_{pat}", "lesion_id": pat * 10 + k, "img_id": iid,
                         "diagnostic": ["NEV", "BCC", "SEK", "MEL", "ACK"][pat % 5],
                         "fitspatrick": [1, 2, 3, 4, 5, 6, None][pat % 7]})
    # cross-cohort duplicate: PAD image identical to a HAM image
    Image.open(tmp_path / "ham10000" / "images" / "ISIC_0201.jpg").save(d / "PAT_0_1.png")
    pd.DataFrame(rows).to_csv(tmp_path / "pad_ufes_20" / "metadata.csv", index=False)
    return tmp_path


def test_unmapped_diagnosis_fails():
    df = pd.DataFrame({"dx": ["nv", "mystery"]})
    with pytest.raises(UnmappedDiagnosisError):
        harmonise(df, "ham10000", LABELS)


@pytest.mark.parametrize("policy,expected", [("malignant", 1.0), ("benign", 0.0), ("exclude", None)])
def test_premalignant_policy(policy, expected):
    out = harmonise(pd.DataFrame({"dx": ["akiec", "mel", "nv"]}), "ham10000", {**LABELS, "premalignant_policy": policy})
    assert out["malignant"].iloc[1] == 1 and out["malignant"].iloc[2] == 0
    assert (pd.isna(out["malignant"].iloc[0]) if expected is None else out["malignant"].iloc[0] == expected)
    assert out["melanoma"].tolist() == [0, 1, 0]


def test_binary_column_cohorts():
    ddi = harmonise(pd.DataFrame({"malignant": [True, False], "disease": ["melanoma-in-situ", "seborrheic-keratosis"]}),
                    "ddi", LABELS)
    assert ddi["malignant"].tolist() == [1, 0] and ddi["melanoma"].tolist() == [1, 0]


def test_near_pairs_matches_bruteforce():
    rng = np.random.default_rng(1)
    h = rng.integers(0, 2**63, 700, dtype=np.uint64)
    h[5] = h[600] ^ np.uint64(0b101)  # distance 2
    got = {(i, j) for i, j, _ in near_pairs(h, 4, chunk=64)}
    want = {(i, j) for i in range(len(h)) for j in range(i + 1, len(h))
            if bin(int(h[i]) ^ int(h[j])).count("1") <= 4}
    assert got == want and (5, 600) in got


def test_pipeline_end_to_end(raw):
    ham, rep = load_cohort("ham10000", raw, LABELS)
    pad, rep2 = load_cohort("pad_ufes_20", raw, LABELS)
    assert rep["rows_kept"] == 120 and set(ham["group_source"]) == {"lesion"}
    assert set(pad["group_source"]) == {"patient"} and pad["group_id"].nunique() == 40
    assert {"I-II", "III-IV", "V-VI", "unknown"} <= set(pad["fst_group"])
    m = pd.concat([ham, pad], ignore_index=True)
    validate_manifest(m)

    h = hash_images(m["path"].tolist(), workers=2)
    pairs = duplicate_pairs(m, h, max_dist=4)
    within = pairs[(pairs["scope"] == "within") & ~pairs["same_group"]]
    cross = pairs[pairs["scope"] == "cross"]
    assert {"ham10000:ISIC_0000", "ham10000:ISIC_0010"} <= set(within[["image_a", "image_b"]].values.ravel())
    assert {"ham10000:ISIC_0201", "pad_ufes_20:PAT_0_1"} <= set(cross[["image_a", "image_b"]].values.ravel())

    m["split_group"] = split_groups(m, pairs)
    assert m["split_group"].nunique() < m["group_id"].nunique()

    cv = nested_grouped_cv(m, 5, 3, seed=0)
    check_no_group_leakage(cv)
    # the planted within-cohort duplicates land in the same outer fold
    f = cv.set_index("image_id")["outer"]
    assert f["ham10000:ISIC_0000"] == f["ham10000:ISIC_0010"]
    # and the cross-cohort pair too
    assert f["ham10000:ISIC_0201"] == f["pad_ufes_20:PAT_0_1"]

    lo = loso(m, 3, seed=0)
    check_no_group_leakage(lo)
    # holding out PAD: its duplicate in HAM is excluded from training
    row = lo.set_index("image_id").loc["ham10000:ISIC_0201"]
    assert row["inner_pad_ufes_20"] == -2


def test_leakage_check_catches_violation():
    bad = pd.DataFrame({"image_id": ["a", "b"], "group": ["g", "g"], "outer": [0, 1], "inner_0": [-1, 0]})
    with pytest.raises(AssertionError):
        check_no_group_leakage(bad)


def test_source_features(raw):
    p = next((raw / "ham10000" / "images").glob("*.jpg"))
    feats = source_features(p)
    assert list(feats) == SOURCE_FEATURES and feats["width"] == 128
