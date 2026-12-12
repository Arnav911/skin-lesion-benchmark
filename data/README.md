# Datasets

Download each into `data/raw/<name>/`. Confirm the licence and terms on each source page before use and record them in the table.

| Name | Modality | Size (approx.) | Group IDs | Where | Access | Licence (confirm) |
|---|---|---|---|---|---|---|
| ham10000 | Dermoscopic | 10,015 imgs, ~3 GB | lesion_id | Harvard Dataverse | Open | CC BY-NC 4.0 |
| bcn20000 | Dermoscopic | ~19k imgs | lesion/patient (check) | ISIC Archive / Figshare | Open | CC BY-NC family |
| isic2020 | Dermoscopic | 33,126 imgs; full JPEG ~23 GB (use resized copy) | patient_id | ISIC Challenge / Kaggle SIIM-ISIC | Open (Kaggle login) | CC BY-NC |
| pad_ufes_20 | Smartphone clinical | 2,298 imgs | patient_id, Fitzpatrick | Mendeley Data | Open | CC BY 4.0 |
| ddi | Clinical | 656 imgs | Fitzpatrick | Stanford AIMI | Request + data-use agreement | Research only |
| fitzpatrick17k | Clinical | ~16.5k imgs | Fitzpatrick | GitHub CSV of image URLs | Download script; some URLs dead | Research only (check) |

Notes
- HAM10000 and BCN20000 overlap the ISIC Archive: run the cross-dataset duplicate audit before treating either as external.
- Record download date and file checksums in `data/raw/MANIFEST.csv`.

## Expected layout (what the loaders look for)
Images may sit anywhere under the cohort folder; they are matched to metadata by file name (without extension).

| Folder | Metadata file the loader searches for | Image id column |
|---|---|---|
| data/raw/ham10000/ | `HAM10000_metadata*` | image_id |
| data/raw/bcn20000/ | `bcn*.csv`, else `metadata.csv` | isic_id / bcn_filename |
| data/raw/isic2020/ | `train.csv` or `ISIC_2020_Training_GroundTruth*.csv` | image_name |
| data/raw/pad_ufes_20/ | `metadata.csv` | img_id |
| data/raw/ddi/ | `ddi_metadata.csv` | DDI_file |
| data/raw/fitzpatrick17k/ | `fitzpatrick17k.csv` | md5hash |

Column names follow each source's documentation and must be confirmed on download: a loader stops with the
real column list if they differ, and any diagnosis not mapped in `configs/labels.yaml` stops the build.

## Download
```bash
python scripts/download_data.py ham10000 isic2020   # official Dataverse / Kaggle (needs ~/.kaggle/access_token)
```
PAD-UFES-20: Mendeley blocks scripted downloads. Download `metadata.csv` and `imgs_part_1.zip`–`imgs_part_3.zip`
from https://data.mendeley.com/datasets/zr7vgbcyr2/1 into `data/raw/pad_ufes_20/`, then run
`python scripts/download_data.py pad_ufes_20` to verify SHA-256 checksums and extract.
Every verified file is logged in `data/raw/MANIFEST.csv` (committed).

## Phase 1 pipeline
```bash
python scripts/build_manifest.py     # -> data/processed/manifest.csv + manifest_report.json
python scripts/audit_duplicates.py   # -> data/audit/ (hashes, contamination list, split groups)
python scripts/make_splits.py        # -> data/splits/grouped_cv_seed*.csv, loso_seed*.csv
```
