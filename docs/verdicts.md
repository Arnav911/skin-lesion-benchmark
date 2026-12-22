# Verdicts on H1–H4

Status 2026-12-22. Built from `results/summary/*.csv` (tables: `results/paper/tables.md`, rebuilt by
`bash scripts/rebuild_results.sh`). Frozen ImageNet-21k backbones with nested linear probes, seeds 0–2, AK excluded
(D-002). Fine-tuning check (D-030): done for ResNet-50 and ViT-B, all 5 checks hold for both (see H3). Melanoma-only task (D-031): done, the
primary pattern recurs (external drop for every deep model, no model beats the baseline after Holm; ViT-B ranks
first there, Swin-B in the primary task). Each verdict below names what could still change it.

| | Hypothesis | Verdict | Strength |
|---|---|---|---|
| H1 | Removing leakage lowers internal performance; a source-only model beats chance | **Supported** | Leakage effect real but small (≤ 0.014 AUROC); source signal large |
| H2 | Larger train–val gaps / bumpy curves predict larger external drops | **Not supported** | Underpowered: only \|rho\| ≥ 0.49 detectable |
| H3 | Architecture differences shrink to non-significance; cohort differences stay large | **Supported, with a qualification** | Deep vs handcrafted differences remain on some cohorts |
| H4 | Explanation faithfulness falls more than accuracy under shift / on darker skin | **Not supported** | Stable over 3 seeds; skin-type arm underpowered |

---

## H1: leakage and source shortcuts

**Claim.** Removing cross-dataset near-duplicates and source shortcuts lowers internal performance, and a
source-only model scores well above chance.

**Part 1: leakier splits inflate in-domain AUROC. Supported, small effect** (D-029, table 5)
- An image-level random split raises mean within-cohort AUROC for every model: ResNet-50 +0.014 [0.012, 0.016],
  EfficientNetV2-S +0.014, ViT-B +0.009, Swin-B +0.007, handcrafted +0.003 (Holm p 0.005 each).
- The rise is largest on BCN20000 (+0.019 to +0.030), which has about 3.5 images per lesion.
- Our extra duplicate merging on top of the released patient/lesion groups adds almost nothing (−0.0005 to +0.003).
- The audit did find real contamination:
  - 433 exact copies inside ISIC 2020;
  - HAM10000 near-copies filed under different lesion IDs;
  - 61 cross-cohort pairs merged at cosine ≥ 0.96 (D-003).
- The 18,711 look-alike ISIC 2020 pairs filed under different patients are not leakage: none of the 200 reviewed
  is the same lesion, and the LOSO control shows the same AUROC change (D-027, table S2).

**Part 2: source-only models beat chance. Strongly supported** (D-018, table 6)
- **Cohort membership alone:** ranks malignancy at a pooled AUROC of 0.869, against 0.932–0.947 for the deep
  models.
- **The lesion-free pixel model:** pooled AUROC 0.852, within-cohort 0.646. On held-out ISIC 2020 it reaches 0.773,
  above every deep model (0.738–0.761).
- **Cohort identification:** frozen features identify the cohort with balanced accuracy 0.95–0.99 (chance 0.25).

**What it means.** For frozen features, lesion-level leakage costs about 0.01 AUROC. The larger optimism comes from
two other places:
- **Pooling cohorts:** pooled 0.93–0.95 vs within-cohort 0.84–0.88.
- **The external drop:** 0.065–0.105, the mean over the 4 matched cohorts.

**Could change.** Fine-tuned networks can memorise lesions, so this leakage estimate is a lower bound. D-030
fine-tunes on cleaned splits only, so it will not measure leakage under fine-tuning (stated as a limitation).

---

## H2: learning dynamics as an early warning

**Claim.** Larger train–validation gaps or non-monotonic partition curves predict larger external drops.

**Verdict: not supported** (D-021, table 7)
- **Primary test.** The train–val AUROC gap against the external drop gives a within-cohort Spearman rho of +0.10
  (permutation p 0.66, n = 30 model × held-out cohort).
- **Secondary predictors.** None of the four survives Holm on the external drop.
  - `cohort_spread` (rho −0.75) is an artefact of in-domain AUROC being part of the drop.
- **Exploratory, opposite direction.** Bumpier inner validation curves go with *higher* held-out AUROC (rho +0.55,
  Holm p 0.033). Not pre-specified as primary, so it is reported as hypothesis-generating only.
- **Data scaling (D-022, table 8).** More same-source data raises in-domain AUROC faster than held-out AUROC:
  - +0.028 vs +0.016 per doubling;
  - in-domain is steeper in 23 of 30 curves.
  - So the external drop *widens* with more data (ViT-B 0.104 → 0.148).

**What it means.** Dynamics visible in-domain do not warn about external failure. Adding data from the same sources
improves in-domain AUROC more than transfer.

**Limits.**
- Power: n = 30 can only detect |rho| ≥ 0.49 (D-032).
- Linear probes have short, smooth dynamics.
- D-030 adds fine-tuning curves for 2 models, but only 6 points per model, so it is descriptive, not a new test of
  H2.

---

## H3: architecture vs cohort

**Claim.** Architecture differences shrink to non-significance under nested grouped CV, while cohort differences
stay large.

**Verdict: supported, with a qualification** (D-017, tables 2–4)
- **Architectures barely differ held out.** Mean held-out AUROC over 6 cohorts is 0.719 (ResNet-50) to 0.743
  (Swin-B), a range of 0.024.
  - Friedman (6 blocks): p 0.21.
  - No deep model beats the handcrafted baseline after Holm (p ≥ 0.25).
- **Cohorts differ far more.** Deep-model held-out AUROC by cohort runs from 0.61–0.66 on DDI to 0.78–0.85 on
  HAM10000, a range of about 0.19, eight times the architecture range.
- **Qualification: the cohort-level bootstrap (primary) does separate deep models from the handcrafted baseline on
  some cohorts:**
  - PAD-UFES-20: +0.12 to +0.18.
  - BCN20000: +0.02 to +0.10.
  - HAM10000: three of four deep models.
  - Not on ISIC 2020 or DDI. On Fitzpatrick17k only Swin-B (+0.077 [0.036, 0.120]).
- **Most of the non-significance is power, not equivalence.** With 6 blocks, Wilcoxon + Holm cannot go below p 0.125
  (D-032). The minimum detectable difference is 0.017–0.026 on HAM10000/BCN20000 and 0.07–0.085 on DDI.

**What it means.** Which cohort you test on matters far more than which architecture you pick. The deep-over-
handcrafted gain is real on some cohorts but vanishes on DDI and ISIC 2020. Write it as "small and cohort-dependent",
not "no difference".

**Fine-tuning (D-030) confirms it.** Fine-tuned ResNet-50 and ViT-B keep the sign and widen the gain over the
baseline (+0.081 and +0.075 held-out AUROC, vs +0.040 and +0.054 as probes). Fine-tuning adds +0.041 (CI 0.029 to
0.053) and +0.021 (CI 0.008 to 0.033); the two end within 0.006 of each other, and the external drop stays
(0.137, 0.142). The skin-tone gap widens under fine-tuning (to -0.042 and -0.078).

---

## H4: explanation quality under shift

**Claim.** Explanation faithfulness falls on external cohorts and on Fitzpatrick IV–VI more than accuracy does.

**Verdict: not supported, and stable** (D-024/D-025/D-033, tables 11–12)
- **Primary test (Grad-CAM).** Held out vs in-domain, faithfulness loses 8–20 % of its above-chance skill and
  accuracy loses 10–25 %. D = loss_F − loss_A ranges from −0.09 to +0.06; every CI includes 0 and Holm p is 1.0.
- **Same answer with the seed-1 and seed-2 heads:** Holm p ≥ 0.24 (D-033).
- **The bigger finding: most standard maps are not faithful at all.**
  - Grad-CAM is the only method above both the random map and the centred-disc map for every model (+0.06 to +0.14).
  - Integrated Gradients is at or below random.
  - Attention rollout is at the level of a centred disc.
  - ViT Grad-CAM++ is not even reproducible across seeds (map rho 0.02–0.04).
- **Skin type.** Faithfulness on V-VI vs I-II: every CI includes 0 and is wide (about 130 V-VI images), so there is
  no evidence either way.

**What it means.** Explanation quality gives no warning beyond accuracy under shift. The problem comes earlier: most
saliency maps do not beat trivial baselines.

**Limits.**
- Backbones are frozen, so map stability measures dependence on the head and fold only.
- The blur-reference normalisation fails for low-confidence models (EfficientNetV2-S).

---

## Other results the paper rests on

**E5 equity** (D-023, table 10)
- Every deep model has lower AUROC on V-VI than on I-II (−0.03 to −0.12); the handcrafted baseline does not.
  - Only Swin-B reaches nominal significance: −0.115 [−0.202, −0.020], Holm p 0.055.
- At the locked threshold, ResNet-50 and EfficientNetV2-S miss more V-VI cancers:
  - sensitivity −0.131 [−0.218, −0.039] and −0.113 [−0.215, −0.009].
- Write: "consistent direction, underpowered", not "no gap".

**E4 calibration** (table 9)
- Inner-fold temperature scaling does not transfer:
  - held-out ECE up to 0.55 (PAD-UFES-20);
  - calibration slope 0.14–0.29 on DDI.

**E7 operating point** (D-026/D-032, tables 13–14)
- A threshold locked for specificity 0.80 misses the target per cohort in 20/20 in-domain and 21/24 held-out cells.
- At that threshold deep models are less accurate than "always predict the majority class" on 4 of 6 held-out
  cohorts (DDI −0.22 to −0.41).
- Acting on held-out probabilities is worse than treat-all/treat-none in 87 of 120 decision-curve cells.

**Robustness** (D-028, table S1)
- Counting AK as benign lowers deep-model AUROC by 0.023–0.035, so absolute AUROC depends on the AK policy.
- No conclusion changes: the external drop and the deep-vs-baseline signs hold under both policies.

## One-paragraph summary for the abstract

Under a protocol with grouped, de-duplicated splits, nested selection and leave-one-source-out testing on six
cohorts, four ImageNet-21k backbones reach 0.84–0.88 within-cohort AUROC but 0.72–0.74 on held-out cohorts.
Architectures differ by at most 0.024, while cohorts differ by about 0.19. Lesion-level leakage inflates in-domain
AUROC by at most 0.014, whereas pooling cohorts inflates it by about 0.08. Lesion-free image context alone reaches
0.85 pooled AUROC. Neither learning dynamics nor explanation faithfulness predicts the external drop. Calibration,
locked operating points and decision value do not transfer. AUROC on Fitzpatrick V-VI is consistently but not
significantly lower.
