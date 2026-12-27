# skin-lesion-benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25684049.svg)](https://doi.org/10.5281/zenodo.25684049)

Leakage-audited, learning-dynamics-reported, multi-cohort benchmark of skin lesion classifiers.

## Setup (macOS)
```bash
cd ~/dev/skin-lesion-benchmark
bash setup.sh            # venv + packages + environment check
source .venv/bin/activate
```
Datasets: see `data/README.md`. Full requirements: `docs/requirements.md`. Project context for Claude: `CLAUDE.md`.

## Released splits and audit lists
The grouped splits and leakage-audit lists behind the paper are in `release/` (no images; DDI rows withheld under
its data-use agreement). See `release/README.md` for what each file holds, how to restore the DDI rows if you hold
DDI, and how to rerun everything.

## Licence and citation
Code: MIT (`LICENSE`). Released lists: CC BY 4.0 (`release/LICENSE.md`). The cohorts' images keep their own
licences, several of them non-commercial (`data/README.md`). To cite, see `CITATION.cff`.
