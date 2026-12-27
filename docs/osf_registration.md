# OSF registration: Reproducible Benchmarking of Skin Lesion Classifiers

Text for an OSF registration (suggested type: **OSF Preregistration** template, answering the data-status
questions as below, or **Open-Ended Registration** with this file attached). Attach the frozen repository
snapshot: commit hash, `configs/`, `docs/protocol.md`, `docs/decisions.md`.

## 0. Status disclosure (read first)

This registration is filed **after** most analyses were run. It is **not** a preregistration of those analyses.
Its purpose is to timestamp the protocol, the full decision log and the code, and to state for each analysis
whether its plan was fixed before its results were seen. Every decision carries a date in
`docs/decisions.md`, and the git history gives the order of plan and result commits.

| Experiment | Plan (decision) | Plan fixed before results? | Evidence |
|---|---|---|---|
| E1 leakage audit (levels 1-3) | D-001-D-010, D-016 | Rules fixed before any model was trained; the duplicate cutoff (D-003) was calibrated by visual review of audit pairs, not on model results | commits 1ef49cb, 0055961 |
| E1 level 4 source shortcut | D-018 | Designed before running; run with the full sweep | e4b921a |
| Primary metric | D-019 (mean within-cohort AUROC) | **No.** Adopted after E1 showed a cohort-prior score reaches pooled AUROC 0.864. Pooled AUROC is still reported | D-019 rationale |
| Probe search range | D-017 (supersedes D-015) | **No.** Widened after the first sweep hit the search edges (88 % of fits at the epoch cap). Selection uses inner validation only; truncated-search results kept as sensitivity | D-017 rationale |
| E2 dynamics card, H2 test | D-021 | Same day as results; not separately committed beforehand | ae0c880 |
| E2 scaling curves | D-022 | Same day as results; not separately committed beforehand | c11bce7 |
| E3/E4 model comparison, LOSO | D-011-D-015, D-017, D-019 | Models, pretraining, splits and statistics fixed before training; the primary metric was not (see D-019) | 811a832, a32c8b9 |
| E5 equity | D-023 | Same day as results; not separately committed beforehand | 01583eb |
| E6 XAI design | D-024 | Fixed after a 20-image smoke test, before the full run (the smoke test changed the IG baseline; disclosed in D-024) | 09cffd3 |
| E6 H4 analysis | D-025 | **Yes.** Committed and pushed before the full results existed | 04baad7, then results c0d9aec |
| E7 operating point | D-026 | Written immediately before running; not separately committed beforehand | 6bac3da |
| Within-ISIC duplicates | D-027 | Review rule fixed before review; impact check designed during review | 4e87552 |
| AK label sensitivity | D-028 | **Yes.** Rule and script committed and pushed before any AK result existed | 4e87552 |
| Leaky vs cleaned splits (E1, H1 part 1) | D-029 | **Yes.** Rule and script committed and pushed before any run | f432752 |
| Fine-tuning sensitivity | D-030 | **Yes.** Nested plan, code and checks committed and pushed before the nested runs; an earlier one-split version (5b18bc5) was stopped after 2 of 10 units and superseded (its two logged AUROCs are disclosed in D-030) | (amendment commit) |
| Melanoma-vs-rest secondary task | D-031 | **Yes.** Plan committed 5 days before the results were committed | 3619b25, then results 851ed1a |
| E7 per-class errors, majority baseline, power | D-032 | **Yes.** Plan committed before the results (same day; descriptive, on existing predictions) | ff46ec8, then results f1a0c80 |
| E6 explanation stability across seeds | D-033 | **Yes.** Plan committed the day before the results were committed | f1a0c80, then results cc80a47 |
| Analyses added after pre-submission review (training-curve figures, per-cohort thresholds, CI for the H2 correlation, insertion and deletion reported separately) | none (review response) | **No.** Added after all results were known, in response to a reviewer; descriptive only, no model was retrained | f4583e6 |

## 1. Title, authors
Leakage-audited external validation of skin lesion classifiers across six public cohorts.
Arnav Jain, Amrit Raj Dhar; supervisor Dr. Logeswaran K. CHRIST University.

## 2. Description
An evaluation study, not a new model. Four ImageNet-21k-pretrained backbones (ResNet-50 BiT, EfficientNetV2-S,
ViT-B/16, Swin-B) and a matched handcrafted-feature baseline are compared as linear probes on frozen features
under nested patient/lesion-grouped cross-validation and leave-one-source-out (LOSO) validation across six cohorts.
Every selection step uses inner validation only.

## 3. Hypotheses (verbatim from `docs/protocol.md`)
- H1: removing cross-dataset near-duplicates and source shortcuts lowers internal performance; a source-only
  model scores well above chance.
- H2: larger train-validation gaps or non-monotonic partition curves predict larger external drops.
- H3: architecture differences shrink to non-significance under nested grouped CV; cohort differences stay large.
- H4: explanation faithfulness falls on external cohorts and Fitzpatrick IV-VI more than accuracy does.

Note on H4: the analysis uses groups I-II / III-IV / V-VI (the binning DDI is released in), so "IV-VI" was
operationalised as V-VI vs I-II (secondary) and III-IV vs I-II (D-025).

## 4. Data (existing data; all public or under data-use agreement)
| Cohort | Images used | Malignant | Group key | Role |
|---|---|---|---|---|
| HAM10000 | 9,688 | 1,627 | lesion | train / LOSO held out |
| BCN20000 | 15,755 | 8,238 | lesion | train / LOSO held out |
| ISIC 2020 | 33,126 | 584 | patient | train / LOSO held out |
| PAD-UFES-20 | 1,568 | 1,089 | patient | train / LOSO held out |
| DDI | 652 | 171 | image | external test only (D-009) |
| Fitzpatrick17k (retrievable neoplastic subset) | 1,059 | 678 | image | external test only (D-009, D-020) |

Exclusions: actinic keratosis (D-002; sensitivity analyses D-028), non-neoplastic Fitzpatrick17k (D-007),
BCN20000 metastases/scars/blank (D-016). Duplicates: exact copies and embedding near-duplicates (cosine >= 0.96)
merged into one split group (within HAM10000, BCN20000, Fitzpatrick17k and across cohorts); LOSO drops training
copies of held-out images (D-003-D-005). DDI images are used under the Stanford data-use agreement and are not
redistributed.

## 5. Design and variables
- Outcome: malignant vs benign (melanoma vs rest secondary). Predictors: frozen 224-px features (D-011, D-013).
- Splits: nested grouped CV (outer 5 / inner 3, stratified by malignant x cohort) and LOSO (inner 3), 3 seeds.
- Probe: AdamW linear head, weight decay and epochs chosen on inner validation (D-017); temperature scaling and
  threshold (maximum sensitivity at specificity >= 0.80) fitted on inner out-of-fold logits, then locked.
- Metrics: AUROC (primary: mean within-cohort, D-019), AUPRC, Brier, ECE (15 bins), calibration slope/intercept,
  locked-threshold sensitivity/specificity/PPV/NPV, net benefit.

## 6. Analysis plan and inference criteria
Per experiment, as recorded in `docs/decisions.md`:
- H1/E1: source-only controls and source prior vs chance; in-domain minus LOSO AUROC per cohort.
- H2/E2: within-cohort Spearman of inner train-val AUROC gap with external drop, permutation p (D-021);
  scaling slopes per doubling (D-022).
- H3/E3-E4: Friedman over held-out cohorts, per-cohort model-minus-baseline AUROC with paired cluster-bootstrap
  CIs (1,000 draws over patients/lesions), Holm correction (D-017 notes).
- E5: AUROC gap V-VI minus I-II, DDI + Fitzpatrick17k, 2,000 paired cluster-bootstrap draws, Holm over 5 models (D-023).
- H4/E6: share of above-chance skill lost, faithfulness (Grad-CAM, insertion - deletion minus random map) vs AUROC;
  D > 0 supports H4; Holm over 4 models (D-025).
- E7: per-cohort deviation from the locked specificity target, held out vs in-domain; decision curves (D-026).
Two-sided alpha 0.05 after Holm within each pre-specified family. CIs are 95 % percentile intervals.
Underpowered contrasts are reported as such, not as evidence of no effect.

## 7. Deviations from the original proposal
- Linear probes only; the proposal's fine-tuning of a model subset has not been run (compute). All conclusions are
  about frozen-feature probes.
- Primary metric changed to mean within-cohort AUROC (D-019) and probe search widened (D-017); see Section 0.
- Fitzpatrick17k reduced to the 1,059 retrievable neoplastic images (D-020).
- Within-ISIC 2020 cross-patient look-alikes not merged; reviewed instead (D-027).

## 8. Prospective component
Analyses whose plans are fixed here or earlier, before their results:
- D-029 leaky vs cleaned splits (plan committed in f432752 before the runs).
- D-030 fine-tuning of ResNet-50 and ViT-B, full nested design (plan committed before the runs; supersedes a stopped one-split version).
- D-028 AK label sensitivity (plan committed in 4e87552 before the runs finished). Outcome under the pre-specified
  rule: not robust for AK-as-benign scored on all images (AUROC -0.023 to -0.035); robust otherwise; conclusions unchanged.
- Any further confirmatory analysis will be added to `docs/decisions.md` and committed before it is run.

## 9. Materials
Code, configs, released grouped splits and audit lists (`release/`, DDI rows withheld under its data-use
agreement; `scripts/rebuild_ddi_rows.py` restores them for DDI holders), decision log: GitHub repository (made
public at submission), https://github.com/Arnav911/skin-lesion-benchmark, and its Zenodo archive,
doi:10.5281/zenodo.25684049 (all versions). Snapshot registered here: v1.0.2, commit
5113bc09afa17e78dbb37f413c2aad4a1135607b, doi:10.5281/zenodo.25684470 (v1.0.0 and v1.0.1 lack `release/`). Results tables are regenerated from `results/` by the scripts named in each decision.
