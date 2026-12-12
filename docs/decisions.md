# Decisions log

Every choice that can change a reported number. Status: PENDING → LOCKED (date). Lock all before the
protocol is preregistered on OSF; after that, changes go in the change log in docs/protocol.md.

| ID | Decision | Current setting | Status | Where |
|---|---|---|---|---|
| D-001 | Group key | patient_id, else lesion_id, else image (flagged `group_source=image`) | PENDING | `data/schema.py::assign_groups` |
| D-002 | Premalignant lesions (actinic keratosis; HAM10000 `akiec` incl. Bowen's; PAD `ACK`; BCN `AK`) | counted as malignant; sensitivity analysis with `benign` and `exclude` | PENDING | `configs/labels.yaml` |
| D-003 | Near-duplicate threshold | pHash 64-bit, Hamming ≤ 6, to calibrate by visual review of pairs at distances 0–10; embedding cosine threshold added once features exist | PENDING | `configs/audit.yaml` |
| D-004 | Within-cohort duplicates | different groups linked by a duplicate are merged into one split group | PENDING | `audit/duplicates.py::split_groups` |
| D-005 | Cross-cohort duplicates | pooled CV: merged into one split group; LOSO: training copies of a held-out cohort's images are dropped (`inner_<k> = -2`) | PENDING | `data/splits.py` |
| D-006 | Pooled CV stratification | outer and inner folds stratified by malignant × cohort | PENDING | `data/splits.py` |
| D-007 | Fitzpatrick17k "non-neoplastic" | excluded from the malignant-vs-benign task | PENDING | `configs/labels.yaml` |
| D-008 | ISIC 2020 label | `target` column (melanoma = malignant in this cohort) | PENDING | `configs/labels.yaml` |
| D-009 | Cohorts without patient or lesion IDs (DDI, Fitzpatrick17k) | image-level groups; used as external test only, never pooled for training, unless duplicates are fully removed | PENDING | — |

## Notes
- D-002: AK is a precursor, not a cancer; many benchmarks still map `akiec` to malignant. Report the primary
  analysis with one policy and the other two as sensitivity analyses.
- D-009: image-level groups cannot stop leakage between photos of the same lesion, which is why these
  cohorts are safer as held-out tests.
