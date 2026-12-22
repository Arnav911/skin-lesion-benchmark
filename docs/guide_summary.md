# Project status for Dr. Logeswaran K

**Reproducible benchmarking of skin-lesion classifiers.** Arnav Jain, Amrit Raj Dhar. Status as of 19 December 2026.

## Where we are

**Experiments**
- All seven experiments (E1–E7) have finished on the frozen-backbone protocol:
  - 6 cohorts (4 used for training and testing, DDI and Fitzpatrick17k test-only);
  - 4 deep backbones plus a handcrafted baseline;
  - 3 seeds each.
- **The two additions you approved on 17 Dec:**
  - **Explanation stability across seeds (D-033): done.** The conclusions are the same in all 3 seeds.
  - **Fine-tuning check (D-030):**
    - Done for ResNet-50 and ViT-B (22 Dec). All 5 pre-specified checks hold for both: the conclusions do not
      depend on frozen features.
    - Fine-tuning raises held-out AUROC by 0.041 (ResNet-50) and 0.021 (ViT-B), but in-domain rises too, so the
      drop stays. The skin-tone gap gets wider, not smaller.
- **Melanoma-only secondary task (D-031): done (22 Dec).** The same pattern holds: every deep model drops on new
  cohorts, and no model beats the handcrafted baseline after correction. Melanoma is harder (held-out AUROC
  0.62-0.72), and the best model changes (ViT-B instead of Swin-B).

**Process**
- Every analysis choice is in the decisions log (D-001 to D-033). Each plan was committed before its run.
- One command rebuilds every number and table from the saved model outputs.

## What we found

| Hypothesis | Verdict | Key number |
|---|---|---|
| H1: leakage inflates results; source-only models beat chance | **Supported** | Image-level splits add ≤ 0.014 AUROC; lesion-free image context alone reaches 0.85 pooled AUROC |
| H2: learning dynamics predict the external drop | **Not supported** | Spearman rho 0.10, p 0.66 |
| H3: architecture matters less than cohort | **Supported, qualified** | Architectures differ by 0.024 AUROC held out; cohorts by about 0.19 |
| H4: explanation quality fails before accuracy | **Not supported** | Grad-CAM faithfulness loss minus accuracy loss −0.09 to +0.06, every CI includes 0; stable over 3 seeds |

**Main messages for the paper**
1. **External drop.** Models reach 0.84–0.88 AUROC within a cohort but 0.72–0.74 on unseen cohorts.
2. **Pooling cohorts flatters results more than leakage does.** Pooled AUROC is about 0.08 higher than within-cohort.
3. **Little survives transfer beyond ranking.** Calibration, locked thresholds and decision value do not transfer.
   - On 4 of 6 unseen cohorts the models are less accurate than always predicting the majority class.
4. **Darker skin (Fitzpatrick V-VI).**
   - Every deep model has lower AUROC there than on I-II, but none is significant after correction.
   - At the locked threshold, two models miss more cancers on V-VI (nominal p < 0.05, not corrected for multiple tests).
5. **Saliency maps.** Most standard maps are no better than a random or centred-disc map. Only Grad-CAM is
   consistently faithful.

## Next steps

| When | What |
|---|---|
| Dec 2026 – Jan 2027 | Final tables and figures; literature review and first draft |
| Jan – Feb 2027 | Literature re-check; full draft for *Academia Biology*; TRIPOD+AI and CLAIM checklists |
| Feb 2027 | Your review of the draft |
| Mar 2027 | Public release of code, splits and duplicate lists (no DDI images, per its data-use agreement); OSF registration; Zenodo DOI; submission before 31 March |

**Nothing needs your decision right now.** All experiments are finished; next we write the paper.
