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
