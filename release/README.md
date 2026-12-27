# Released splits and leakage-audit lists (v1.0.2)

This folder holds the grouped splits and the duplicate-audit lists behind every number in the paper
*Leakage-audited external validation of skin lesion classifiers across six public cohorts*. It contains lists only.
No images from any cohort are included.

- Licence: CC BY 4.0 for these lists (see `LICENSE.md`). The code is under MIT (see `../LICENSE`).
- How to cite: see `../CITATION.cff`.
- Source commit of the lists: in `MANIFEST.json` (`source_commit`).
- Archive: Zenodo, DOI [10.5281/zenodo.25684049](https://doi.org/10.5281/zenodo.25684049) (all versions; v1.0.0 and v1.0.1 were archived before these lists were added and do not contain them).

## What is included

| File | Rows | What it is |
|---|---|---|
| `splits/grouped_cv_seed{0,1,2}.csv` | 60,137 each | Nested grouped cross-validation on the four training cohorts: `outer` fold 0–4, `inner_<k>` fold 0–2 for outer fold k |
| `splits/loso_seed{0,1,2}.csv` | 61,196 each (652 withheld) | Leave-one-source-out: `outer` = held-out cohort, `inner_<cohort>` = inner fold when that cohort is held out |
| `audit/split_groups.csv` | 61,196 (652 withheld) | `group_id` (patient, else lesion, else image) and `split_group` (groups joined by duplicate merging); splits never cut a `split_group` |
| `audit/image_hashes.csv` | 61,196 (652 withheld) | MD5 of each image file and its 64-bit perceptual hash (hex) |
| `audit/duplicate_pairs.csv` | 119,320 (112 withheld) | Every image pair with pHash Hamming distance ≤ 6 or identical MD5, within and across cohorts |
| `audit/embedding_candidates.csv` | 24,115 (5 withheld) | Pairs among each image's 10 nearest neighbours with cosine ≥ 0.95 between frozen ResNet-50 features; `merged` marks the pairs joined into one split group |
| `audit/isic_within_review.csv` | 200 | Visual review of ISIC 2020 look-alike pairs across patients (decision D-027) |
| `audit/audit_summary.json` | – | Aggregate counts of the audit (no identifiers) |
| `MANIFEST.json` | – | SHA-256 and row count of each file, rows withheld, and the SHA-256 of the full original file |

Codes in the `inner_*` columns: `0`, `1`, `2` = inner fold; `-1` = the row belongs to the held-out (test) unit;
`-2` = never used for training in that unit (test-only cohorts DDI and Fitzpatrick17k, and images that share a
split group with the held-out cohort).

Image identifiers are `<cohort>:<original file id>`, so they can be matched to each source's own metadata after you
download it.

## What is withheld, and why

The Diverse Dermatology Images (DDI) cohort is shared by Stanford under a research data-use agreement that does not
allow us to redistribute it. Every row that names a DDI image or group has been removed: its 652 split rows, hashes
and group rows, 112 duplicate pairs and 5 embedding pairs. The column `inner_ddi` stays, because it holds the fold
of each non-DDI image when DDI is the held-out cohort and names no DDI image.

DDI never changes the split of any other image: it is test-only, and no image from another cohort shares a split
group with it. Removing it therefore leaves every other row exactly as it was.

## Putting the DDI rows back

If you have DDI under its own agreement, `scripts/rebuild_ddi_rows.py` puts the rows back with the same pipeline
functions that made them and checks each rebuilt file against the SHA-256 of the original in `MANIFEST.json`:

```bash
# 1. request DDI from Stanford AIMI and unpack it to data/raw/ddi/ (see data/README.md)
python scripts/build_manifest.py          # data/processed/manifest.csv; DDI is the only cohort it needs here
python scripts/rebuild_ddi_rows.py        # writes data/audit/ and data/splits/ (add --force to overwrite)
```

It reports each file as `identical to original`, `copied`, or `DIFFERS from original`. On the authors' machine it
rebuilt `image_hashes.csv`, `duplicate_pairs.csv`, `split_groups.csv` and the three LOSO files byte for byte, in
under a minute. Use the package versions in `requirements-lock.txt`; other pandas or scikit-learn versions may
order rows or folds differently. The 5 DDI embedding pairs are not rebuilt, because they need ResNet-50 features of
every image; none of them was merged, so they change no split. Rerun `scripts/audit_duplicates.py` on a full copy
to get them.

## Using the lists without DDI

Copy the folders into place, then run the rest of the pipeline:

```bash
mkdir -p data/audit data/splits
cp release/audit/* data/audit/ && cp release/splits/* data/splits/
```

The DDI held-out unit then cannot be evaluated. The grouped cross-validation does not involve DDI.
We have not tested a full run without DDI.

## Rerunning everything

From the downloaded cohorts (see `data/README.md`) to the numbers, tables and figures in the paper:

```bash
bash setup.sh && source .venv/bin/activate
python scripts/build_manifest.py
python scripts/audit_duplicates.py        # or copy the released lists as above
python scripts/make_splits.py
python scripts/extract_features.py --model all
python scripts/extract_features.py --model controls
python scripts/run_cv.py --model all --design grouped_cv --seed all
python scripts/run_cv.py --model all --design loso --seed all
python scripts/run_cv.py --model controls --design grouped_cv --seed all
python scripts/run_xai.py
bash scripts/rebuild_results.sh           # every summary table (results/summary, results/paper)
python scripts/revision_analyses.py       # analyses added in response to review
python scripts/paper_figures.py           # figures
```

Sensitivity runs (scaling curves, leaky splits, actinic keratosis policy, melanoma-vs-rest, fine-tuning, XAI seeds)
each have their own decision in `docs/decisions.md`, which names the script and configuration used.

## How this folder was made

`python scripts/make_release.py` reads `data/splits/` and `data/audit/`, drops every row naming a withheld cohort,
checks that the string `ddi:` appears in no output file, and writes `MANIFEST.json`.
