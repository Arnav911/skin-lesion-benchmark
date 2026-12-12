# Protocol (frozen once preregistered)

## Hypotheses
- H1: removing cross-dataset near-duplicates and source shortcuts lowers internal performance; a source-only model scores well above chance.
- H2: larger train–validation gaps or non-monotonic partition curves predict larger external drops.
- H3: architecture differences shrink to non-significance under nested grouped CV; cohort differences stay large.
- H4: explanation faithfulness falls on external cohorts and Fitzpatrick IV–VI more than accuracy does.

## Experiments
E1 leakage audit · E2 learning dynamics · E3 model comparison · E4 external (LOSO) · E5 equity · E6 explainability · E7 clinical operating point

## Change log
| Date | Change | Reason |
|---|---|---|
| 2026-12-12 | Added `test_only_cohorts: [ddi, fitzpatrick17k]` to default.yaml | D-009: no patient IDs, so never used for training (before preregistration) |
