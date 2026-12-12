# Reproducible Benchmarking of Skin Lesion Classifiers

Final-year B.Tech project (CHRIST University). Students: Arnav Jain, Amrit Raj Dhar. Guide: Dr. Logeswaran K.
Target: Academia Biology special issue "ML in Biomedical Research: From Learning Dynamics to Reproducible Discovery" — submit before 31 March 2027.

## Goal
Re-evaluate skin-lesion classifiers under a protocol that removes every known source of optimism, then test whether
in-domain learning dynamics and XAI quality predict the out-of-domain performance drop. This is an evaluation study, not a new model.

## Five components
1. Four-level leakage audit: exact/near duplicates, lesion/patient overlap, cross-dataset duplicates, acquisition-source shortcuts (source-only negative-control model).
2. Learning-dynamics card per model/fold: per-epoch curves, train→val→test monotonicity, gap, fold variance, data-scaling curves (10–100%).
3. Leave-one-source-out (LOSO) across ≥ 4 cohorts: AUROC, AUPRC, ECE, calibration slope/intercept, Brier; recalibration fitted on inner folds only.
4. Baseline-controlled XAI: Grad-CAM, Grad-CAM++, IG, attention rollout scored by deletion/insertion AUC vs random and centred-disc baselines.
5. Honest stats + equity: Friedman + post hoc vs matched baseline; per-Fitzpatrick metrics with bootstrap CIs; locked-threshold sensitivity.

Hypotheses H1–H4 and experiments E1–E7 are in docs/protocol.md.

## Non-negotiable rules (leakage)
- Splits are grouped by patient_id, else lesion_id. Groups never cross train/val/test.
- All preprocessing, augmentation statistics, scalers, calibration and thresholds are fitted inside the training fold only.
- Early stopping uses inner validation only. Test data never chooses anything.
- Thresholds are locked on validation (max sensitivity at specificity ≥ 0.80), then applied unchanged.
- Every run is config-driven (configs/*.yaml), seeded, and writes fold-level outputs to results/.
- Same input resolution and pretraining for every model.

## Layout
- configs/ — protocol settings (default.yaml is the frozen protocol)
- data/raw — downloaded cohorts (gitignored); data/splits — released grouped splits; data/audit — contamination lists
- src/skinbench/ — data, audit, models, train, evaluate, xai, stats, utils
- scripts/ — entry points; notebooks/ — exploration only, never the source of reported numbers
- docs/ — protocol, requirements, decisions log (docs/decisions.md)
- tests/ — pytest; run `python -m pytest -q tests`

## Environment
- Dev: MacBook (Apple Silicon, PyTorch MPS). Full sweeps: Colab/Kaggle GPU (T4 or better).
- Setup: `bash setup.sh` (creates .venv, installs requirements, runs scripts/check_env.py).

## Conventions
- Python 3.10+, type hints, small pure functions; keep dependencies minimal.
- Report with TRIPOD+AI and CLAIM checklists in mind.
