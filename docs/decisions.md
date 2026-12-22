# Decisions log

Every choice that can change a reported number. Status: PENDING → DECIDED (students, date) → APPROVED (guide sign-off) → LOCKED (+ OSF registration). After preregistration, changes go in the change log in docs/protocol.md.

Guiding principle: when in doubt, choose the option a sceptical reviewer cannot call optimistic, and report
the alternative as a sensitivity analysis. That is the paper's own argument, so the design must live by it.

| ID | Decision | Choice | Why | Status | Where |
|---|---|---|---|---|---|
| D-001 | Group key | patient_id, else lesion_id, else image (`group_source` records which) | Patient is the unit that leaks; lesion is the best fallback | APPROVED 2026-12-17 (decided 2026-12-12) | `data/schema.py` |
| D-002 | Actinic keratosis (HAM `akiec` incl. Bowen's, PAD `ACK`, BCN AK, DDI/Fitz17k AK) | **Excluded** from the primary task; sensitivity analyses with AK = malignant and AK = benign | AK is a precursor, not cancer; the ISIC Archive itself labels it "Indeterminate". Either forced label adds label noise that differs by cohort. Showing how much the policy moves results supports the paper's thesis | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/labels.yaml` |
| D-003 | Near-duplicate detection | Cosine of frozen ResNet-50 (IN-21k) features, calibrated by visual review. Merge/drop at cosine ≥ 0.96 for cross-cohort pairs and within HAM10000; exact file copies everywhere; pairs ≥ 0.95 written to a review list. pHash is not used for decisions | pHash is neither specific nor sensitive on dermoscopy; the embedding separates copies from different lesions with a narrow ambiguous band (notes below). Merging errs toward caution: a false merge only keeps two look-alike lesions in one fold | APPROVED 2026-12-17 (decided 2026-12-12; cutoff 0.96 confirmed by guide) | `configs/audit.yaml` |
| D-004 | Within-cohort duplicates | linked groups merged into one split group | Duplicates under different lesion IDs exist in HAM10000 | APPROVED 2026-12-17 (decided 2026-12-12) | `audit/duplicates.py` |
| D-005 | Cross-cohort duplicates | pooled CV: merged into one split group; LOSO: training copies of the held-out cohort's images dropped (`inner_<k> = -2`) | The test cohort stays intact; training never sees it | APPROVED 2026-12-17 (decided 2026-12-12) | `data/splits.py` |
| D-006 | Pooled CV stratification | outer and inner folds stratified by malignant × cohort | Keeps every fold's case mix comparable | APPROVED 2026-12-17 (decided 2026-12-12) | `data/splits.py` |
| D-007 | Fitzpatrick17k "non-neoplastic" | excluded | Not part of a malignant-vs-benign lesion task | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/labels.yaml` |
| D-008 | ISIC 2020 label | `target` (melanoma = malignant in this cohort) | Only melanoma is labelled malignant in ISIC 2020 | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/labels.yaml` |
| D-009 | Cohorts without patient/lesion IDs (DDI, Fitzpatrick17k) | **external test only**, never in training or pooled CV | DDI has 656 images of 570 patients with no patient ID in the release, so same-patient leakage cannot be ruled out; as test-only sets that cannot inflate anything. They are also the skin-tone (E5) test sets, which should be held out anyway | APPROVED 2026-12-17 (decided 2026-12-12) | `scripts/make_splits.py` (to implement) |
| D-010 | ISIC 2020 image source | 256-px resized JPEGs (Kaggle cdeotte/jpeg-melanoma-256x256) | Originals are ~23 GB; every model sees 224 px anyway. Limitation: resolution cues for the source-only control are lost (original sizes are in train.csv) | APPROVED 2026-12-17 (decided 2026-12-12) | `scripts/download_data.py` |
| D-011 | Pretraining | **all ImageNet-21k → ImageNet-1k**: `resnetv2_50x1_bit.goog_in21k_ft_in1k`, `tf_efficientnetv2_s.in21k_ft_in1k`, `vit_base_patch16_224.augreg_in21k_ft_in1k`, `swin_base_patch4_window7_224.ms_in22k_ft_in1k` | One pretraining corpus for every model (the protocol's rule), with each at full strength. ImageNet-1k-only ViTs are known to be weak, which would let reviewers say H3 ("architectures don't differ") came from handicapping transformers | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/models.yaml` |
| D-012 | Matched baseline | the same linear head on 166 handcrafted colour/texture features | In linear-probe mode every deep model already *is* logistic regression on frozen features; the meaningful comparison is "deep features vs no deep learning", under the identical pipeline | APPROVED 2026-12-17 (decided 2026-12-12) | `models/handcrafted.py` |
| D-013 | Input transform | bicubic resize shorter side → 224, centre crop 224; per-checkpoint pretraining mean/std; no augmentation for linear probes | Same geometry for all models; nothing fitted on our data | APPROVED 2026-12-17 (decided 2026-12-12) | `models/backbones.py` |
| D-014 | ECE | 15 equal-width bins on P(malignant); calibration slope/intercept and Brier also reported | ECE alone is bin-sensitive; slope/intercept are bin-free | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/models.yaml` |
| D-015 | Probe training | AdamW lr 1e-3, batch 512, ≤ 30 epochs, patience 5, unweighted BCE; weight decay from {1e-5 … 1e-2} by mean inner-val loss; final refit for the median inner best epoch; temperature and locked threshold fitted on inner out-of-fold logits | Test data never chooses anything (unit-tested); unweighted loss keeps probabilities calibratable | APPROVED 2026-12-17 (decided 2026-12-12) | `train/probe.py` |
| D-016 | BCN20000 extra classes | "Melanoma metastasis" (633) and "Scar" (314) excluded; blank diagnosis (1,156) excluded; diagnosis_3, falling back to diagnosis_2 | Metastases and scars are not primary skin lesions; unlabelled images cannot be scored | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/labels.yaml` |
| D-017 | Probe search range (supersedes the limits in D-015) | ≤ 200 epochs, patience 10; weight decay from {0, 1e-3, 1e-2, 1e-1, 1, 10} | The first full sweep (2026-12-12) chose the 30-epoch cap in 88 % of inner fits and the smallest weight decay (1e-5) in 90 %, with median temperature 0.75: the search was truncated, not deciding. With the wider range, early stopping ends inside the range and temperatures sit near 1. `scripts/aggregate.py` reports edge-of-grid rates on every run (`selection_check.csv`). The truncated-search results are kept as a sensitivity analysis | APPROVED 2026-12-17 (decided 2026-12-12) | `configs/models.yaml` |
| D-018 | E1 level 4: source-only negative control | Two lesion-free feature sets run through the identical probe, splits and statistics: `source_pixels` (16 cues from the outer 10 % ring and corners of the 224 px model input: colour, vignette, darkness, sharpness/noise, illumination gradient) and `source_file` (original width, height, aspect, megapixels, file size, JPEG bytes per pixel, PNG flag). Plus a source-prior reference (score = training-fold malignant rate of the image's cohort, or cohort + HAM10000 site) and a cohort-identifiability probe for every feature set. Shortcut evidence = pooled AUROC well above 0.5 for any of these; the paper's primary pooled metric is therefore paired with mean within-cohort AUROC | The lesion is centred, so the ring carries acquisition, not pathology; a unit test checks that changing the central region changes no feature. File cues are partly artefacts of our ISIC 2020 download (D-010) and are reported with that caveat | APPROVED 2026-12-17 (decided 2026-12-13) | `audit/source_features.py`, `scripts/source_audit.py` |
| D-019 | Primary discrimination metric for pooled grouped CV | **mean within-cohort AUROC**; pooled AUROC reported alongside, never alone | E1 (2026-12-13): scoring each image only by its cohort's training-fold malignant rate gives pooled AUROC 0.864, so pooled AUROC mostly measures cohort identity when prevalence differs (BCN20000 52 %, ISIC 2020 1.8 %). Deep models: pooled 0.93-0.95 vs within-cohort 0.83-0.87 | APPROVED 2026-12-17 (decided 2026-12-13) | `scripts/source_audit.py` |
| D-020 | Fitzpatrick17k availability and PAD-UFES-20 source | Fitzpatrick17k: only the 1,083 of 4,497 neoplastic images hosted on atlasdermatologico.com.br are retrievable (every md5 matches the release); the 3,408 dermaamin.com links return 404, so the set is **1,059 images** after excluding 24 actinic keratosis. PAD-UFES-20: official Mendeley archive, SHA-256 verified; 1,568 images (730 ACK excluded), 969 patients/lesion groups | The retrievable Fitzpatrick17k subset is not a random sample (atlas-specific mix: 257 BCC, 212 SCC, 83 melanoma, plus mycosis fungoides, Kaposi sarcoma, porokeratosis), so it is reported as a test-only external set with that limitation, never pooled. Its 22 near-identical pairs are merged into one group so bootstrap CIs do not double-count | APPROVED 2026-12-17 (decided 2026-12-13) | `scripts/download_fitzpatrick17k.py`, `configs/audit.yaml` |
| D-021 | E2 card and H2 test | Card per model x held-out cohort x seed from inner folds only: train-val AUROC gap (**primary H2 predictor**), val-train loss gap, inner-fold SD, val-loss non-monotonicity, best epoch, spread of within-cohort OOF AUROC; outcome external_drop = mean within-cohort inner-OOF AUROC - held-out AUROC. Test: Spearman after ranking within each held-out cohort (seed-averaged), permutation p (10,000, shuffled within cohort); Holm over secondary predictors | Between-cohort differences dominate the drop (DDI vs HAM10000), so an unstratified correlation would mostly measure which cohort is held out. The held-out curve is plotted as monitor only; a unit test checks card values never read it. DDI and Fitzpatrick17k share one training pool, so their card values coincide | APPROVED 2026-12-17 (decided 2026-12-13) | `evaluate/dynamics.py`, `scripts/dynamics_cards.py` |
| D-022 | E2 data-scaling curves | LOSO, seed 0, training fractions {0.1, 0.25, 0.5, 0.75, 1.0} of training *groups*; subsets nested (one seeded order, first k) and stratified by cohort x group label; held-out cohort and inner-fold assignment unchanged; same probe search (D-017) at every fraction. Summary: AUROC gain per doubling (OLS on log2 fraction), in-domain (mean within-cohort inner OOF) vs held-out | Nesting removes subset noise between fractions; cohort stratification keeps the training mix fixed so the curve measures quantity, not composition. One seed only (compute); between-fraction differences under ~0.02 are within seed noise (LOSO seed SD up to 0.023) | APPROVED 2026-12-17 (decided 2026-12-14) | `train/probe.py::subsample_groups`, `scripts/scaling_curves.py` |
| D-023 | E5 equity analysis | LOSO held-out predictions of DDI and Fitzpatrick17k (primary; FST I-II, III-IV, V-VI; unknown excluded) and PAD-UFES-20 (secondary; III-IV vs I-II only, V-VI n = 8). Per group: AUROC, sensitivity/specificity at the threshold locked on inner validation, ECE; nothing refitted per group. 95 % CI: 2,000 cluster-bootstrap draws, split groups resampled within each FST group, same draw for all models (paired). **Primary**: AUROC gap V-VI minus I-II, equal-weight mean of DDI and Fitzpatrick17k, Holm over the 5 models; also gap minus the handcrafted baseline's gap. Groups need >= 10 cases per class. Sensitivity analysis `in_scope`: malignant cases restricted to diagnoses the training cohorts contain (melanoma, BCC, SCC) | A deployed model is not recalibrated per skin type, so locked-threshold rates are the clinically relevant ones. DDI V-VI malignancies are mostly mycosis fungoides (26/48), absent from training, so the unrestricted contrast mixes skin type with diagnosis mix | APPROVED 2026-12-17 (decided 2026-12-14) | `stats/equity.py`, `scripts/equity.py` |
| D-024 | E6 explainability design | Models: the seed-0 heads that produced the reported predictions, refitted deterministically (`fit_final`) and accepted only if they reproduce the saved logits (all 44: max difference 0). ViT/Swin patch embedding computed as unfold + matmul (identical maths) because the MPS input-gradient of a stride-16 conv runs at 3 img/s. Sample: 200 images per unit, half malignant; external = each LOSO held-out cohort (DDI/Fitz17k spread over FST I-II/III-IV/V-VI), in-domain = grouped-CV outer-test images of each training cohort; same images for every model. Each image explained for the model's own decision (sign of logit). Methods: Grad-CAM, Grad-CAM++, Integrated Gradients (32 steps, **black baseline**), attention rollout (ViT only: undefined for Swin's shifted windows); references: smooth random map and centred disc. Score: deletion and insertion AUC (16 steps) of P(explained class), blurred image (sigma 10) as reference for both; ties broken randomly | Blurred, not black, reference because black borders/corners are an E1 acquisition cue. IG's baseline must differ from the scoring reference: with the blur baseline IG is scored on its own integration path (smoke test: insertion minus deletion 0.41-0.64 vs -0.02-0.04 with black); kept as sensitivity `integrated_gradients_blur`. Every map must beat the random and centred-disc references to count as faithful | APPROVED 2026-12-17 (decided 2026-12-14) | `xai/`, `scripts/refit_heads.py`, `scripts/run_xai.py`, `configs/default.yaml: xai` |
| D-025 | E6 / H4 analysis plan | Faithfulness per image = insertion AUC - deletion AUC minus the same image's random-map score (chance 0); accuracy = AUROC of the saved logits on the same images (chance 0.5). Common scale: share of above-chance skill lost, loss_F = 1 - F_new/F_ref, loss_A = 1 - (A_new-0.5)/(A_ref-0.5); H4 statistic D = loss_F - loss_A (> 0 supports H4). **Primary:** Grad-CAM, held-out (LOSO) vs in-domain (grouped-CV test) on BCN20000/HAM10000/ISIC 2020/PAD-UFES-20, cohort means equally weighted; Holm over 4 models. Secondary: Fitzpatrick V-VI and III-IV vs I-II on held-out DDI + Fitzpatrick17k; per-cohort contrasts. Sensitivity: every other method; `excess_norm` = sum(excess)/sum(p_full - p_ref) (removes the part explained by lower confidence); excess over the centred disc. CIs: 2,000 paired cluster-bootstrap draws over split groups within setting x cohort x label x FST | Fixed before the full E6 run finished, from the smoke test only. Relative loss puts two metrics with different chance levels on one scale; Grad-CAM is primary because it is defined for every model; normalised variant guards against 'faithfulness fell only because confidence fell' | APPROVED 2026-12-17 (decided 2026-12-15) | `stats/xai.py`, `scripts/xai_analysis.py` |
| D-026 | E7 operating-point analysis | Thresholds as frozen (max sensitivity at specificity >= 0.80 on inner OOF temperature-scaled predictions), applied unchanged; 0.70 and 0.90 relocked from the saved inner OOF logits as sensitivity analyses (0.80 relocked too and required to reproduce the saved thresholds and locked predictions exactly: it does, all 5 models x 3 seeds x 11 outer folds). Settings on the same images: held out (LOSO, 6 cohorts) and in-domain (pooled grouped-CV outer test, 4 training cohorts). **Primary:** per model, mean |achieved specificity - target| over the 4 matched cohorts, held out minus in-domain (D_spec), target 0.80, Holm over 5 models. Also oracle sensitivity at the target (chosen on test labels: ceiling only), Spearman of the deviation with calibration intercept and prevalence shift, decision curves (pt 0.01-0.50; gain = NB - max(treat all, 0) with CIs at 0.05/0.10/0.20/0.30). CIs: 1,000 paired cluster-bootstrap draws over (split group x label) units within cohort | A threshold is only useful if it delivers the operating point it was chosen for; decision curves show whether acting on the calibrated probability beats the default strategies. Plan written in this session before running, not committed beforehand | APPROVED 2026-12-17 (decided 2026-12-16) | `evaluate/decision.py`, `scripts/operating_point.py` |
| D-027 | Within-ISIC 2020 near-duplicates across patients | Not merged (unchanged from D-003). Reviewed: all 120 different-patient pairs at cosine >= 0.97 plus 40 random pairs each from 0.96-0.97 and 0.95-0.96, at thumbnail and (borderline) full resolution, with ISIC metadata (sex, age, site). Worst-case impact bounded by dropping every ISIC test image that has any >= 0.95 different-patient candidate in another fold, against the same drop on LOSO ISIC predictions (no ISIC in training, so no leakage possible) | Visual review found no same-lesion pair; the impact check bounds what could still be missed | APPROVED 2026-12-17 (decided 2026-12-16) | `data/audit/isic_within_review.csv`, `results/summary/isic_within_dup_*.csv` |
| D-028 | AK sensitivity analysis (D-002) | AK relabelled malignant / benign; full protocol rerun (manifest, features for the 2,173 added images, audit, grouped splits, LOSO + pooled CV), seed 0, all 5 models; `configs/ak_{malignant,benign}.yaml`, `scripts/ak_sensitivity.sh`. Compared with primary on mean within-cohort LOSO AUROC, in-domain AUROC (4 cohorts) and external drop, evaluated on all images and on non-AK images only. **Robust** if every model's change is within max(0.02, 2 x SD over the 3 primary seeds) and every model-minus-baseline sign is unchanged | Shows how much the label policy moves the results, as D-002 promised. Plan and script committed before any AK result existed | APPROVED 2026-12-17 (decided 2026-12-16) | `scripts/ak_compare.py` |
| D-029 | E1 / H1 part 1: leaky vs cleaned splits | Pooled nested CV rerun with only the split unit changed (`split_unit` in `configs/leaky_{group,image}.yaml`): `image` = random image-level split, `group` = patient/lesion groups without duplicate merging, against the protocol's audited groups; same features, probe search, seeds 0-2, all 5 models. Outcome: in-domain mean within-cohort AUROC (D-019), pooled AUROC alongside. Contrasts image - cleaned (primary) and group - cleaned; paired cluster bootstrap (2,000 draws, audited groups resampled within cohort, same draws for all), Holm over 5 models. **H1 part 1 supported** if image - cleaned > 0 with Holm p < 0.05 for all 4 deep models. `group` - cleaned is the size of the duplicate-merging step; no claim if its CI includes 0 | The proposal's E1 promised an original-vs-cleaned comparison; until now H1 part 1 rested only on the cohort-prior argument (D-019). Plan and script committed before any leaky-split run | APPROVED 2026-12-17 (decided 2026-12-16) | `scripts/leakage_compare.py` |
| D-030 | Fine-tuning sensitivity analysis (proposal: fine-tune a subset) | **Full nested design** (amended 2026-12-17, students' decision; supersedes the one-split version of 5b18bc5). ResNet-50 and ViT-B/16 (same IN-21k checkpoints, D-011) fine-tuned end to end under LOSO on the seed-0 splits; 5 units per backbone (each training cohort held out, plus one unit on all four for DDI and Fitzpatrick17k). Per unit, exactly as the probes (D-015): 3 grouped inner folds, each model early-stopped on its own validation fold (BCE, patience 3, max 15 epochs) -> inner OOF logits -> temperature and locked threshold on the OOF logits -> final model on all training rows for the median best inner epoch (same lr schedule, stopped there) -> one prediction of the held-out cohort. AdamW lr 1e-4, wd 0.05, 1 warm-up epoch + cosine over 15 epochs, effective batch 64, unweighted BCE; augmentation random-resized crop (0.6-1), flips, rotation 90, mild colour jitter; eval = D-013 resize + centre crop from a 256 px cache. No hyperparameter search; seed 0 (seeds 1-2 optional if time allows). Gradient accumulation (`--micro-batch`) and fp16 (`--amp`, CUDA) allowed on small GPUs: no batch-dependent layers in either backbone. Held-out metrics are not logged during the run. Analysis `scripts/finetune_compare.py`: in-domain = inner OOF AUROC (D-021) for fine-tuned models and probes alike; conclusions **hold** if, for each fine-tuned model, (1) mean external drop > 0, (2) the sign of held-out AUROC minus the handcrafted baseline matches the probe's, (3) AUROC on FST V-VI < I-II, (4) calibrated ECE > 0.10 in at least one held-out cohort, (5) locked-threshold specificity misses 0.80 by > 0.05 in >= 3 of 6 held-out cohorts; fine-tuned minus probe AUROC with cluster-bootstrap CI is descriptive. **Disclosure:** the superseded one-split run was stopped after 2 of 5 ResNet-50 units; its log showed held-out AUROC 0.748 (BCN20000) and 0.853 (HAM10000). Those outputs (`results/finetune/`) are not used; the switch to the nested design is a protocol choice (consistency with the probes), not a response to them | Approved by the guide 2026-12-17; answers "does this hold beyond frozen features?" under the same nesting as the main benchmark. Plan, code and analysis committed before the nested runs | APPROVED 2026-12-17 (amended 2026-12-17) | `scripts/finetune.py`, `src/skinbench/train/finetune.py`, `scripts/finetune_compare.py` |
| D-031 | Secondary task: melanoma vs rest (proposal slides 5, 15) | Same frozen protocol, splits, probe search, seeds 0-2 and all 5 models; only the label changes (`label: melanoma`, `configs/melanoma.yaml`; every non-melanoma lesion, malignant or not, is 'rest'). Splits stay stratified by malignant (melanoma is a subset). Reported with the primary tables (`scripts/aggregate.py --sub melanoma`): LOSO AUROC per held-out cohort, mean within-cohort AUROC, in-domain vs LOSO drop, delta vs baseline with cluster-bootstrap CI, Friedman + Holm. Descriptive; the question is whether the primary pattern recurs: (a) external drop > 0 for every deep model, (b) no model beats the baseline after Holm across held-out cohorts. DDI (21 melanomas) flagged as unstable; ISIC 2020 is the same task as primary (only melanoma is malignant there) | Promised in the proposal; shows whether conclusions depend on the task definition. Plan committed before any run | APPROVED 2026-12-17 | `configs/melanoma.yaml`, `scripts/run_cv.py` (`label`) |
| D-032 | E7 extras and power statements (proposal slides 17-18) | Descriptive, on existing LOSO held-out predictions (seeds 0-2, locked threshold unchanged): share called malignant per harmonised diagnosis class (melanoma, BCC, SCC, nevus, keratosis, other/unknown benign; >= 10 images), 2x2 confusion per cohort, majority-class baseline (accuracy max(prev, 1-prev), balanced accuracy 0.5) beside model accuracy/balanced accuracy. Power: minimum detectable model-vs-baseline AUROC difference per held-out cohort (80 %, 2.80 x bootstrap SE), smallest detectable Spearman rho for H2 (n = 30), smallest Wilcoxon/Holm p with 6 blocks | Completes E7 as proposed and gives the power statement the proposal promised; no new fitting. Script committed before running | APPROVED 2026-12-17 | `scripts/e7_extras.py` |
| D-033 | E6 explanation stability across seeds (proposal slide 18) | Same 1,941-image sample and settings as D-024, explained with the seed-1 and seed-2 heads (refitted with `refit_heads.py --seed s`; all reproduce the saved logits, max |diff| 0); grouped-CV images re-assigned to the seed-s outer fold that tested them. Seeds 1-2 rerun maps and deletion/insertion; seed 0 maps recomputed without rescoring (`--maps-only`); every map kept at 56x56. Map stability: per image x method Spearman between seed pairs (mean of 3 pairs), median/IQR per model x method x setting, against a different-image floor. Score stability: Spearman over images of excess faithfulness between seeds. Conclusions **stable** if in every seed Grad-CAM has the largest share of cells with excess-over-random CI above 0 for every model, and no primary H4 contrast has D > 0 with Holm p < 0.05. Backbones are frozen, so this measures dependence on the fitted head and fold, not on backbone training (stated) | Approved by the guide 2026-12-17; the proposal promised stability across folds and seeds. Plan and code committed before the runs | APPROVED 2026-12-17 | `scripts/run_xai.py --seed`, `scripts/xai_stability.py` |

## Notes

- Guide review (2026-12-17): Dr. Logeswaran K approved D-001 to D-029 (incl. D-003 cutoff, D-017 search range,
  D-019 primary metric) and two additions from the proposal: fine-tuning 1-2 models (E3/E4 sensitivity) and
  E6 explanation stability over seeds 0-2. Both get their own decision row, committed before they run.
- D-002 effect on the data so far: HAM10000 10,015 → 9,688 images (327 akiec), DDI 656 → 652;
  BCN20000 will lose 1,088 AK and PAD-UFES-20 its ACK images.
- D-003 findings (2026-12-12, HAM10000 + ISIC 2020 + DDI, 43,797 images):
  - pHash is not specific for dermoscopy: visually reviewed pairs at Hamming distance 0 between HAM10000 and
    ISIC 2020 were all different lesions; some ISIC 2020 images have > 340 neighbours at distance ≤ 6.
  - pHash is also not sensitive enough: a 0–6 % crop + resize to 256 px + JPEG moves pHash by a median of 4 bits
    (90th percentile 10), so distance ≤ 6 misses about a third of such copies.
  - Pixel correlation (RGB or high-pass, 64 px) does not separate copies from different lesions.
  - ORB + RANSAC inliers: true copies 47–170, false matches up to 57 (hair/background), so not usable alone.
  - Confirmed real duplicates: 433 exact file copies within ISIC 2020, 2 within HAM10000 (each within one
    patient/lesion group), and near-identical HAM10000 images under different lesion_ids
    (ISIC_0027027/ISIC_0029036, ISIC_0030074/ISIC_0025226): lesion-level grouping alone leaks.
  - No HAM10000–ISIC 2020 overlap confirmed so far.
- D-003 embedding calibration (2026-12-12; ResNet-50 IN-21k features, 43,466 images):
  - Cosine of known copies: exact files 1.000; synthetic perturbed copies (0-6 % crop, 256 px resize, JPEG q60-90)
    median 0.958, 5th percentile 0.889; the two confirmed HAM10000 near-duplicates 0.968 and 0.983.
    Reviewed different-lesion pairs: median 0.76-0.82, 99th percentile 0.88-0.92.
  - Visual review: all 15 HAM10000-ISIC 2020 pairs at cosine >= 0.97 are the same lesion cropped/scaled
    differently (pHash missed every one). In the 0.95-0.97 band roughly 2-3 of 6 sampled pairs are the same
    lesion; below 0.95 none were.
  - Threshold 0.96 for cross-cohort / within-HAM10000 merging: 61 cross-cohort pairs and 91 pairs in total
    merged; largest split group stays 115 images (an existing ISIC 2020 patient). At 0.95 or lower transitive
    merging builds groups of 1,757+ images, and merging within ISIC 2020 builds 13,494-image groups, so
    within-ISIC pairs (120 different-patient pairs at >= 0.97) are listed for review but not merged.
  - Limitation to state in the paper: duplicates below the cutoff remain possible (perturbed copies fall as low as
    0.85-0.89); the audit finds a lower bound on contamination.
- D-017 statistics (2026-12-12): with 4 LOSO held-out cohorts the Friedman test and Wilcoxon vs baseline cannot
  reach p < 0.05 (minimum two-sided Wilcoxon p with 4 blocks is 0.125). Primary model-vs-baseline evidence is
  therefore the per-cohort AUROC difference with a 95 % paired cluster-bootstrap CI (resampling patients/lesions,
  1,000 replicates, averaged over seeds); Friedman is reported as secondary. Adding PAD-UFES-20 and
  Fitzpatrick17k raises the block count to 6.
- In-domain AUROC (grouped CV) pools the outer-test predictions of the five outer-fold models within each cohort.
- D-018 results (2026-12-13, 3 seeds; `results/summary/source_*.csv`, `cohort_identity.csv`):
  - Source prior: cohort alone, pooled AUROC 0.864; cohort + HAM10000 site 0.874, and site alone ranks
    HAM10000 images at AUROC 0.755 (vidir_molemax 0.7 % malignant vs rosendahl 32 %).
  - `source_pixels` control: pooled 0.867, mean within-cohort 0.687 (ISIC 2020 0.752, HAM10000 0.717,
    BCN20000 0.592); LOSO ISIC 2020 0.781, above every deep model (0.72-0.76).
  - `source_file` control: pooled 0.879 but within-cohort 0.578: mostly a cohort marker (identifies the cohort
    with balanced accuracy 1.00).
  - Cohort identifiable from frozen features: balanced accuracy 0.94-0.99 (deep), 0.90 (handcrafted), 0.84
    (`source_pixels`); chance 0.33.
  - Interpretation: the strongest `source_pixels` cues are ring and corner brightness/colour (single-feature AUROC
    up to 0.74 in ISIC 2020, corners alone 0.70); dark-fraction/vignette cues are weak. Corners rarely contain the
    lesion, so this is context (camera, clinic, surrounding skin / patient phenotype), not lesion spill-over.
    The paper calls these "lesion-free context cues", not purely acquisition. A segmentation-masked variant
    would tighten this (future work / limitation).
- D-020 (2026-12-13): PAD-UFES-20 has 14 near-identical pairs (cosine >= 0.95), all within one patient (no
  cross-fold leakage; one pair has conflicting labels at cosine 1.0, patient PAT_759). No PAD-UFES-20 or
  Fitzpatrick17k pair with a training cohort reaches 0.96. Fitzpatrick17k FST: I-II 304, III-IV 582, V-VI 134,
  unknown 39; DDI V-VI 207; PAD-UFES-20 V-VI only 8 (equity analysis therefore rests on DDI and Fitzpatrick17k).
  Leave-one-source-out now has 6 held-out units (4 training cohorts + 2 test-only), so Friedman has 6 blocks.
- Full rerun v2 (2026-12-14, 4 training cohorts + 2 test-only, D-017 search, 3 seeds; `results/summary/`;
  the D-018 numbers above were from 3 cohorts and are superseded by these):
  - LOSO AUROC, mean over 6 held-out units: Swin-B 0.743, ViT-B 0.733, EfficientNetV2-S 0.730, ResNet-50 0.719,
    handcrafted baseline 0.680, `source_pixels` 0.588, `source_file` 0.533. Hardest held-out units: DDI
    (0.61-0.66) and Fitzpatrick17k (0.64-0.71). Friedman (6 blocks) p 0.21; no model beats the baseline after
    Holm (p_holm >= 0.25).
  - Cluster-bootstrap AUROC difference vs baseline: deep models better on PAD-UFES-20 (+0.12 to +0.18) and
    BCN20000 (+0.02 to +0.10); no difference on DDI or ISIC 2020; Fitzpatrick17k only Swin-B (+0.077, CI
    0.036-0.120); HAM10000 all but Swin-B.
  - Calibration does not transfer: calibrated ECE on PAD-UFES-20 0.33-0.55 and DDI calibration slope 0.10-0.29
    despite inner-fold temperature scaling.
  - Selection check: no weight-decay pick at the top of the grid; 8 % (LOSO) / 12 % (grouped CV) of inner fits at
    the 200-epoch cap; temperature median 0.99.
  - E1: cohort prior pooled AUROC 0.869 (cohort + site 0.877). `source_pixels`: pooled 0.852, mean within-cohort
    0.646 (ISIC 2020 0.772, HAM10000 0.724); LOSO ISIC 2020 0.773, above every deep model (0.738-0.761).
    `source_file`: pooled 0.882, within 0.598. Cohort identity (4 cohorts, chance 0.25): deep 0.95-0.99,
    handcrafted 0.87, `source_pixels` 0.77, `source_file` 1.00.
- D-021 results (2026-12-14, LOSO, 5 models x 6 held-out cohorts, 3 seeds; `results/summary/h2_test.csv`):
  - Primary: train-val AUROC gap vs external drop, within-cohort Spearman 0.10, permutation p 0.66: **H2 not
    supported** for frozen-feature probes (gap vs held-out AUROC: rho 0.18, p 0.40). Other external_drop
    predictors: all Holm p >= 0.36 except cohort_spread (artefact, below).
  - Exploratory (secondary, one of five): val-loss non-monotonicity vs held-out AUROC rho 0.55, Holm p 0.034;
    best epoch 0.44, Holm p 0.12. Direction: bumpier / longer-training inner curves go with *higher* held-out
    AUROC. Not pre-specified as primary, partly shared with model identity (5 models), so reported as
    hypothesis-generating only.
  - `cohort_spread` vs external_drop rho -0.75 (p 0.0004) is an artefact: it correlates with indomain_auroc
    (-0.68), which is part of external_drop, and not with test_auroc (-0.22, p 0.32). Reported as such; the
    script now tests test_auroc as a second outcome for every predictor.
  - Observed instead: deep models raise in-domain AUROC but their external drop grows with it (ResNet-50 drop
    0.19 on BCN20000 vs 0.11 for the handcrafted baseline); per-epoch held-out curves fall while inner-val curves
    rise on BCN20000, DDI and ISIC 2020 (cards, seed 0).
- D-022 results (2026-12-14, LOSO seed 0; `results/summary/scaling_curves.csv`, `scaling_slopes.csv`,
  `results/figures/scaling_curves.png`):
  - Going from 10 % to 100 % of training groups (about 5k to 50k images), mean held-out AUROC rises 0.04-0.07
    (Swin-B 0.699 -> 0.745, ViT-B 0.674 -> 0.733, handcrafted 0.613 -> 0.679), while in-domain AUROC rises more
    (ViT-B 0.779 -> 0.881). The external drop therefore widens with data for every model (ViT-B 0.104 -> 0.148,
    ResNet-50 0.080 -> 0.125, handcrafted 0.031 -> 0.073).
  - Per doubling: in-domain +0.028, held-out +0.016 (mean over 30 model x held-out curves); in-domain is steeper
    in 23/30 curves and in 5/6 held-out units (exception ISIC 2020; Wilcoxon over held-out units p 0.0625, the
    30 curves are not independent). Read: more same-source data buys in-domain accuracy faster than transfer,
    consistent with part of the gain being source-specific.
  - No curve has plateaued at 100 % for deep models; the handcrafted baseline flattens in-domain after 50 %.
  - Single seed: individual held-out curves are noisy (e.g. ResNet-50 on ISIC 2020 peaks at 50 %); only the
    averaged slopes are interpreted.
- D-023 results (2026-12-14, LOSO, 3 seeds; `results/summary/equity_strata.csv`, `equity_gaps.csv`,
  `results/figures/equity_fst.png`):
  - Direction is consistent: every deep model has lower AUROC on Fitzpatrick V-VI than I-II (DDI+Fitz17k mean
    -0.03 to -0.12); the handcrafted baseline does not (+0.03). Primary test: only Swin-B reaches nominal
    significance (-0.115, CI -0.202 to -0.020, p 0.011) and none survives Holm (Swin-B p_holm 0.055). Swin-B's
    gap is also larger than the baseline's (difference -0.142, CI -0.252 to -0.031).
  - `in_scope` (melanoma/BCC/SCC only) makes the gaps larger, not smaller: ViT-B -0.121 (CI -0.222 to -0.018),
    Swin-B -0.132 (-0.243 to -0.022), Holm p 0.093 each. So the deficit is not explained by DDI's out-of-scope
    diagnoses, but DDI V-VI then has only 16 malignant cases.
  - Sensitivity at the locked threshold is lower on V-VI for ResNet-50 (-0.131, CI -0.218 to -0.039) and
    EfficientNetV2-S (-0.113, -0.215 to -0.009): more V-VI cancers missed at the same operating point. DDI
    ResNet-50: sensitivity 0.79 (I-II) vs 0.57 (V-VI).
  - III-IV is not worse than I-II (DDI III-IV is the best group for every model; III-IV minus I-II AUROC
    +0.03 to +0.07). PAD-UFES-20 III-IV vs I-II: -0.01 to -0.07, all CIs include 0.
  - Locked thresholds do not transfer to Fitzpatrick17k (prevalence 0.67): sensitivity 0.80-1.00 but
    specificity 0.05-0.52 for deep models; this belongs to E7.
  - Power: the 95 % CI of the pooled AUROC gap is about +/- 0.09, so gaps below ~0.1 cannot be confirmed with
    341 V-VI images (138 malignant). Report as "consistent direction, underpowered", not as "no gap".

- D-024/D-025 results (2026-12-16, seed-0 heads, 1,941 images x 4 models, 2,000 (setting, image) rows each;
  `results/summary/xai_faithfulness.csv`, `xai_h4.csv`, `results/figures/xai_h4.png`):
  - Run integrity: every explained image reproduces its reported logit (max |diff| 1.5e-4, Swin-B); no NaNs or
    duplicate rows. ~3 h 55 min on the M4 Pro (ResNet/EffNet 1.0, ViT 3.0, Swin 3.5 s/image).
  - Only Grad-CAM is clearly faithful for every model: insertion-minus-deletion above the random map by 0.06-0.14
    (cohort means), above the centred disc by 0.04-0.13, beating random on 66-72 % of images. Grad-CAM++ is
    weaker (0.00-0.06; about random for ViT-B), black-baseline IG is at or below random (-0.03 to +0.01),
    attention rollout is at the level of the centred disc (0.02-0.03). IG with the blur baseline scores 0.34-0.62
    because it is integrated along the scoring path (D-024); not evidence of faithfulness.
  - **H4 not supported (primary).** Grad-CAM, held-out vs in-domain (4 matched cohorts): faithfulness loses
    8-20 % of its above-chance skill, accuracy 10-25 %; D = loss_F - loss_A -0.09 to +0.06, every CI includes 0,
    Holm p 1.0 for all models. Where a faithful explanation exists, it degrades about as much as accuracy, not more.
  - Cohort-level heterogeneity cancels in the pool: on PAD-UFES-20 faithfulness falls more than accuracy (Swin-B
    D +0.61, CI 0.40-0.83; EffNet +0.38, 0.09-0.64); on ISIC 2020 it rises when held out (ResNet D -2.09,
    ViT -1.11, CIs exclude 0; in-domain ISIC Grad-CAM is only 0.02-0.07 above random, so ratios are unstable).
  - Secondary methods: ViT rollout loses all its (small) skill when held out (0.030 -> -0.004, D +0.88, CI
    0.54-1.25); Grad-CAM++ "losses" for ResNet/EffNet (D +2.3, +0.9) are ratio artefacts of in-domain values
    of 0.02-0.05. Neither supports H4 for a method that is faithful in the first place.
  - Skin type (secondary): Grad-CAM V-VI vs I-II loses 5-36 % of faithfulness vs 14-55 % of accuracy; D -0.38 to
    +0.04, all CIs include 0 and are wide (+/- 1 or more): underpowered (~130 V-VI images), no evidence either way.
    III-IV vs I-II: accuracy is higher in III-IV, faithfulness not different.
  - Pre-specified `excess_norm` is unusable for EfficientNetV2-S: on held-out ISIC 2020 and PAD-UFES-20 the blurred
    reference barely changes its prediction (mean p_full - p_ref -0.01), so the ratio divides by ~0. For the other
    models it agrees with the primary except Swin-B, where normalised Grad-CAM faithfulness *rises* held out
    (D -0.60, CI -1.66 to -0.21) because its held-out predictions are less confident. Report as a limitation of
    blur-reference scoring for low-confidence models, not as a result.
  - Paper message: XAI quality does not add a warning signal beyond accuracy under shift; the larger problem is
    that most standard maps are not better than a random or centred-disc map at all.
- D-026 results (2026-12-16, 3 seeds; `results/summary/operating_points.csv`, `threshold_transfer.csv`,
  `threshold_transfer_drivers.csv`, `decision_curves.csv`, `results/figures/operating_points.png`, `decision_curves.png`):
  - The locked threshold meets its target only for the mix it was locked on: pooled in-domain specificity 0.81-0.82
    (all models), but per cohort it misses 0.80 in 20/20 in-domain and 21/24 held-out (deep model x cohort) cells (CI
    excludes 0.80). Held-out specificity at target 0.80, deep models: BCN20000 0.28-0.50, DDI 0.12-0.44,
    Fitzpatrick17k 0.15-0.36, HAM10000 0.48-0.79, PAD-UFES-20 0.79-0.86, ISIC 2020 0.84-0.94 (sensitivity there 0.33-0.52).
  - **Primary, against expectation:** the per-cohort miss is not larger when the cohort is held out. Mean |spec - 0.80|
    over the 4 matched cohorts: in-domain 0.24-0.30, held out 0.14-0.26; D_spec -0.04 to -0.16, every CI below 0, Holm
    p 0.01 (all 5 models; same direction at 0.70 and 0.90, Swin-B at 0.90 n.s.). Over all 6 held-out cohorts the miss
    is 0.22-0.37. Reading: a single threshold cannot carry a specificity target across cohorts whose benign case mix and
    prevalence differ, even in-domain; pooled validation hides it. Report per-site operating points, not pooled ones.
  - Drivers: deviation tracks the prevalence shift between training and held-out cohort (Spearman -0.33, p 0.075,
    n 30 model x cohort; e.g. BCN held out: training prevalence 0.07 vs 0.52, specificity 0.28-0.50; ISIC 2020: 0.41 vs
    0.02, specificity 0.84-0.94) more than the calibration intercept (rho -0.08).
  - Changing the rule moves the trade-off, not the problem: at 0.90 held-out specificity is still 0.31-0.65 on DDI and
    0.31-0.54 on Fitzpatrick17k, and ISIC 2020 sensitivity falls to 0.17-0.35; at 0.70 DDI/Fitz17k specificity is 0.06-0.31.
  - Oracle-shortfall is negative wherever achieved specificity is below target (specificity traded for sensitivity);
    use it only where the target is met (ISIC 2020: 0.06-0.27 sensitivity lost for deep models).
  - Decision curves: on held-out cohorts acting on the calibrated probability is worse than the better default (treat
    all / none) in 87 of 120 (cohort x model x pt in 0.05/0.10/0.20/0.30) cells with CI below 0, better in 21. Useful only on
    HAM10000 (pt 0.02-0.50) and DDI at pt ~0.2-0.35; never on PAD-UFES-20, ISIC 2020 or (deep CNNs) Fitzpatrick17k. In-domain
    the same models are at or above the defaults. The handcrafted baseline is no worse than the deep models here.
  - Paper message (with D-019/E4 calibration): discrimination transfers partly, operating points and decision value do not;
    any deployment needs local recalibration and threshold re-selection on site data.
- D-027 results (2026-12-16): 18,711 different-patient ISIC 2020 pairs at cosine >= 0.95 (120 at >= 0.97, max 0.982);
  only 0-0.1 % involve a melanoma. Visual review of 200 pairs (all 120 at >= 0.97, 80 sampled below): **no pair is the
  same lesion**; they are look-alike small benign nevi under the same dermoscope (shapes, satellite spots and skin
  texture differ). Sex+age+site agree in 7/200 pairs (3.5 %) vs 1.7 % for random different-patient pairs, i.e. not the
  ~100 % expected for one lesion filed under two patients. Apparent repeated pairs are partners of the 433 exact
  within-patient copies (D-003). Worst case (treat every candidate as a duplicate): dropping the ~6,000 flagged ISIC
  test images (11 malignant) lowers in-domain AUROC by 0.017-0.023, but the same drop on LOSO ISIC predictions (no
  leakage possible) lowers it by 0.009-0.024: the fall is case mix (flagged images are typical, easy benign nevi).
  At most ~0.008 AUROC (ViT-B) could be leakage; for the other models <= 0.004. Grouping by patient stands.
- D-028 results (2026-12-16): all 20 runs (2 policies x 2 designs x 5 models, seed 0) finished without error;
  `scripts/ak_compare.py` unchanged since 4e87552. **Pre-specified verdict: not robust** - 8 of 80 cells fail, all
  of them the AK-as-benign policy scored on all images: mean LOSO AUROC -0.023 to -0.035 and in-domain AUROC -0.024
  to -0.031 for the four deep models (tolerance 0.02). Everything else passes: AK-as-malignant on both eval sets
  (|delta| <= 0.019), AK-as-benign on non-AK images (|delta| <= 0.015), the external drop in all 40 cells
  (|delta| <= 0.019), the handcrafted baseline in all cells, and the model-minus-baseline sign in all 16 comparisons
  (deep models stay 0.02-0.06 AUROC above the baseline).
  - Where the fall comes from (deep-model mean, per cohort, benign/all vs primary): PAD-UFES-20 -0.087 held out /
    -0.071 in-domain (730 AK added as negatives), BCN20000 -0.042 / -0.030, DDI -0.047 held out (4 AK; the fall
    stays on non-AK images, so it is the changed training labels, not the added images). Scored on non-AK images
    PAD-UFES-20 and BCN20000 fall at most 0.032. AK are clinically close to BCC/SCC, so as benign they are hard
    negatives that pull down AUROC; as malignant they barely move it.
  - Reading: absolute AUROC depends on the AK label policy by up to ~0.035 (mostly on the cohorts that contain AK),
    so reported AUROCs are conditional on excluding AK. The study's conclusions - size of the external drop, deep
    models above the handcrafted baseline - do not change under either policy. Report as a limitation with
    `results/summary/ak_sensitivity*.csv` in the supplement.
- D-029 results (2026-12-17, pooled grouped CV, 5 models x 3 seeds per design; `results/summary/leakage_splits*.csv`):
  **H1 part 1 supported under the pre-specified rule, but the effect is small.** A random image-level split raises
  in-domain mean within-cohort AUROC for every model (Holm p 0.005 each): ResNet-50 +0.014 (CI 0.012-0.016),
  EfficientNetV2-S +0.014, ViT-B +0.009, Swin-B +0.007, handcrafted +0.003. Pooled AUROC +0.005 to +0.008.
  The inflation is largest in BCN20000 (+0.019 to +0.030; ~3.5 images per lesion), then HAM10000 (+0.005 to +0.011);
  ISIC 2020 and PAD-UFES-20 <= 0.010 with some CIs including 0. Dropping only the duplicate-merging step (patient/
  lesion groups as released) changes AUROC by -0.0005 to +0.003 (only ResNet-50 nominally above 0, +0.003): our
  extra merging matters little for frozen features, the patient/lesion grouping matters more.
  - Reading: with frozen backbones and a linear head, leakage through repeated lesion images buys about 0.01 AUROC.
    The larger optimism in this benchmark is cohort/case mix in pooled AUROC (D-019: pooled 0.93-0.95 vs
    within-cohort 0.84-0.88) and the external drop (0.06-0.12). Frozen features cannot memorise lesions the way
    fine-tuned networks can, so this is a lower bound for fine-tuned models (D-030 uses cleaned splits only).
- D-032 results (2026-12-17, LOSO held-out, seeds 0-2; `results/summary/e7_*.csv`, `power.csv`):
  - Majority-class baseline: at the locked threshold deep models are **less accurate than "always predict the
    majority class"** on 4 of 6 held-out cohorts: DDI (-0.22 to -0.41), HAM10000 (-0.06 to -0.29), ISIC 2020
    (-0.06 to -0.15) and, for 3 of 4, PAD-UFES-20. Better only on BCN20000 (+0.08 to +0.13) and narrowly on
    Fitzpatrick17k. Balanced accuracy stays above 0.5, so accuracy alone would mislead in both directions.
  - Per-class: on ISIC 2020 held out, deep models call only 33-52 % of melanomas malignant (handcrafted 15 %); on
    PAD-UFES-20 34-51 % of melanomas and 45-72 % of BCC. On DDI the transformers call 80-92 % of every class
    malignant, including nevi: the threshold, not the ranking, fails there. HAM10000 nevi: 15-50 % false alarms.
    Missed cancers concentrate in the cohorts whose case mix differs most from training (E7, D-026).
  - Power: minimum detectable model-vs-baseline AUROC difference (80 %) is 0.017-0.026 on HAM10000/BCN20000,
    0.04 on ISIC 2020, 0.05 on PAD-UFES-20, 0.06 on Fitzpatrick17k and 0.07-0.085 on DDI. H2 (n = 30) can only
    detect |rho| >= 0.49. With 6 held-out blocks Wilcoxon + Holm over 4 models cannot reach p < 0.05 (smallest
    adjusted p 0.125), which is why per-cohort bootstrap CIs are the primary E3 evidence (D-017).
- D-033 results (2026-12-18, seeds 0-2, 1,941 images x 4 models; `results/summary/xai_stability_*.csv`,
  `xai_faithfulness_xai_seed{1,2}.csv`, `xai_h4_xai_seed{1,2}.csv`):
  - Pre-specified verdict: **conclusions stable**. In every seed Grad-CAM has the largest share of cells with
    excess-over-random CI above 0 for every model (share 1.0 in all 12 model x seed cases), and no primary H4
    contrast has D > 0 with Holm p < 0.05 (seed 1: D -0.21 to -0.08, Holm p >= 0.40; seed 2: D -0.20 to +0.08,
    Holm p >= 0.24). H4 stays not supported.
  - Map stability (median per-image Spearman between seeds): Grad-CAM 0.84-0.91 in-domain and 0.99 external;
    IG and IG-blur 0.82-0.90 in-domain and 0.98-0.995 external; different-image floors <= 0.14. External maps are
    more stable because all LOSO seeds share one training set and differ only in head initialisation/inner folds.
  - Grad-CAM++ (CNNs, Swin) and attention rollout reach 0.80-1.00 but their different-image floors are 0.49-0.66,
    so those maps are largely image-independent and the high stability is uninformative. **ViT Grad-CAM++ is
    unstable** (median 0.02-0.04, scores rho 0.29-0.31): report it as unreliable, not as a finding.
  - Score stability (Spearman of excess faithfulness between seeds): 0.65-0.97 for every method except ViT
    Grad-CAM++. Limitation stated: frozen backbones, so this measures head/fold dependence only.
- D-030 results, ResNet-50 only (interim; 2026-12-20, seed 0, 5 units, 19-20 Dec on the MacBook, MPS;
  `results/summary/finetune_{cohorts,summary,checks}.csv`; ViT-B/16 not yet run):
  - Pre-specified verdict for ResNet-50: **conclusions hold** (5 of 5 checks). (1) mean external drop 0.137 > 0
    (probe 0.125); (2) held-out AUROC minus handcrafted baseline +0.081, same sign as the probe (+0.040);
    (3) AUROC on FST V-VI minus I-II -0.042 (probe -0.025); (4) calibrated ECE max 0.41 (PAD-UFES-20), > 0.10 in
    5 of 6 cohorts; (5) locked-threshold specificity misses 0.80 by > 0.05 in 6 of 6 cohorts (0.23-0.56 on BCN20000,
    DDI, Fitzpatrick17k, PAD-UFES-20; 0.93-0.94 on HAM10000 and ISIC 2020).
  - Descriptive: fine-tuned minus probe held-out AUROC +0.041 (95 % cluster-bootstrap CI 0.029 to 0.053; 0.760 vs
    0.719), higher on all 6 cohorts (+0.008 BCN20000 to +0.088 DDI). In-domain OOF AUROC rises too (0.88-0.91 vs
    0.82-0.87), so the external drop does not shrink. Inner best epochs 2-9; final models 4-6 epochs.
  - Rebuild check: `bash scripts/rebuild_results.sh --check` reproduced all 41 summary files (tol 1e-9).
  - Stated: one seed, one backbone so far; the verdict covers ResNet-50 only until ViT-B/16 is run.
  - ViT-B/16 run plan (2026-12-20, execution only, no protocol change): split into 8 sessions of whole stages
    (`scripts/finetune.py --stages`, `scripts/finetune_batches.sh 1-8`, ~4-6 h each, ~41 h in all). Stages reseed,
    so the split equals one long run. Measured on the M4 Pro: ViT-B train step 43 img/s with the stock patch
    embedding vs 46 img/s with PatchLinear, so fine-tuning (no input gradient) keeps the stock model.
- D-030 results, final (2026-12-22, seed 0, both backbones; ViT-B/16 run 20-22 Dec in 8 sessions;
  `results/summary/finetune_{cohorts,summary,checks}.csv`, paper tables S4-S5):
  - Pre-specified verdict: **conclusions hold for both fine-tuned models** (5 of 5 checks each). ViT-B/16:
    (1) mean external drop 0.142 > 0 (probe 0.148); (2) held-out AUROC minus handcrafted baseline +0.075, same
    sign as the probe (+0.054); (3) FST V-VI minus I-II AUROC -0.078 (probe -0.037); (4) calibrated ECE max 0.34
    (PAD-UFES-20), > 0.10 in 4 of 6 cohorts; (5) locked-threshold specificity misses 0.80 by > 0.05 in 6 of 6
    (0.06-0.58 on Fitzpatrick17k, DDI, BCN20000, PAD-UFES-20; 0.85-0.96 on HAM10000, ISIC 2020).
  - Descriptive: fine-tuned minus probe held-out AUROC +0.021 for ViT-B (CI 0.008 to 0.033; 0.754 vs 0.733) and
    +0.041 for ResNet-50 (above). ViT-B gains on BCN20000 (+0.079), DDI (+0.043), ISIC 2020 (+0.022) and
    PAD-UFES-20 (+0.009) and loses on HAM10000 (-0.019) and Fitzpatrick17k (-0.010). After fine-tuning the two
    backbones are within 0.006 AUROC (0.760 vs 0.754), so the small architecture range (H3) holds. In-domain OOF
    AUROC 0.88-0.91 for both, so the external drop stays (0.137, 0.142). The skin-tone gap widens under
    fine-tuning for both backbones (ResNet -0.025 -> -0.042, ViT -0.037 -> -0.078): report it as a point
    estimate (no CI pre-specified), worth stating because fine-tuning does not close it.
  - Inner best epochs: ViT-B 2-6 (final 2-4 epochs), ResNet-50 2-9 (final 4-6). Rebuild check after the ViT run:
    41/41 summary files reproduced (tol 1e-9).
- D-031 results (2026-12-22, 5 models x LOSO + grouped CV x seeds 0-2; `results/summary/melanoma/*.csv`, paper
  table S3; ResNet-50 LOSO seeds 0-1 from 17 Dec, the other 28 runs 22 Dec):
  - Pre-specified question (a), external drop > 0 for every deep model: **yes**. Mean in-domain minus LOSO AUROC
    0.084-0.136 (ResNet-50 0.084, EfficientNetV2-S 0.096, ViT-B 0.100, Swin-B 0.136; handcrafted 0.076), and
    > 0 in every training cohort for every deep model (smallest 0.041).
  - Question (b), no model beats the baseline after Holm across held-out cohorts: **yes**. Friedman over all
    models p 0.018; Wilcoxon vs baseline Holm p 0.125 (ResNet-50, ViT-B) to 0.31. As in the primary task, 6
    blocks cannot reach p < 0.05 after Holm.
  - So the primary pattern recurs under the melanoma label. Descriptive: per-cohort delta vs baseline CI above 0
    in 11 of 24 model x cohort cells (BCN20000 all 4, ISIC 2020 3, Fitzpatrick17k 2, HAM10000 1), never below 0.
    Melanoma is harder than malignant vs benign: mean LOSO AUROC 0.615-0.715, 0.02-0.07 below primary for every
    model. ViT-B ranks first (0.715; primary: Swin-B), so the model ranking depends on the task while the drop
    and the baseline result do not.
  - DDI (21 melanomas) is near or below chance for every model (0.35-0.55) and is reported as unstable, as
    pre-specified. Locked-threshold specificity misses 0.80 by > 0.05 in most cells (0.35-0.97).
  - Probe selection matches the primary run (18 LOSO and 15 grouped-CV fits per model x seed). Rebuild check
    after the runs: 46/46 summary files reproduced (tol 1e-9).
