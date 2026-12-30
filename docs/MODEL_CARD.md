# Model card — ProstateDx-MM

> **Research use only.** Not a medical device, not clinically validated, not for diagnosis or
> biopsy decisions. Trained on retrospective public data from three Dutch centres.

Status: **skeleton** (WS7). Every cell marked `PENDING` is filled only from a logged run,
with the MLflow run ID or output path next to it (hard rule 7). Results wait for GATE 5. The
Hugging Face card (WS6 release, CC BY-NC 4.0, only with the owner's approval) is generated
from this file. Structure follows Mitchell et al., *Model Cards for Model Reporting* (FAT*
2019), with the FDA/HC/MHRA transparency principles (Jun 2024) in mind.

## 1. Model details

| Field | Value |
|---|---|
| Name / version | ProstateDx-MM `PENDING` (`model-v1-candidate` → released tag) |
| Model hash (ONNX sha256) | `PENDING (WS6 export)` |
| Code commit / SAP tag | `PENDING` / `sap-v1` |
| Developer | B (individual, unaffiliated researcher), built with Claude Code |
| Date | `PENDING` |
| Type | 3D convolutional network (MONAI DynUNet, ~31 M parameters) with three heads: lesion segmentation → detection map; whole-gland segmentation → volume → PSA density (in-graph, parameter-free); fusion case head over image features, lesion-map summary and a clinical MLP → logit → Platt calibration (ADR-0010) |
| Inputs | Axial T2W, ADC, high-b DWI (HBV), resampled to 3.0 × 0.5 × 0.5 mm and cropped 20 × 256 × 256 around the gland; age (years); PSA (ng/mL, optional) |
| Outputs | Calibrated P(csPCa); lesion detection map (one confidence per connected component); gland volume (mL); PSAD (ng/mL²); inputs used; QC flags |
| Training data | PI-CAI public training and development set (folds 0–3 for development; final model refit on all 1,500 studies after the locked evaluation) |
| Licence | Code Apache-2.0; **weights CC BY-NC 4.0** (inherited from PI-CAI data); non-commercial use only |
| Citation | `PENDING` (Zenodo DOI only on release approval) |
| Contact | GitHub issues on this repository |

## 2. Intended use

Summary of `docs/INTENDED_USE.md`: an adjunct to a radiologist's read of biparametric
prostate MRI, in men referred for raised PSA or suspicion of prostate cancer without prior
treatment, giving a csPCa probability, a lesion map and a measured gland volume/PSAD. **Not**
for screening, autonomous triage, staging, post-treatment imaging, or any use as the sole basis
for a decision. In this repository it is a research and portfolio artefact only.

## 3. Factors

- **Groups and sites evaluated:** centre (RUMC, ZGT, PCNN), scanner vendor (Siemens, Philips),
  age band, PSA band, gland-volume band, PSA available vs not, PI-RADS category (stratification
  only), one external German site (Prostate158, Siemens 3T).
- **Not evaluated:** other vendors (e.g. GE), 1.5 T vs 3 T separately (`PENDING`: depends on
  metadata in `DATA.md`), race/ethnicity (not recorded in the data), post-treatment glands,
  endorectal-coil effects, other countries' referral patterns.
- **Instrumentation:** DWI high-b value (acquired vs computed, b = 1000 vs ≥ 1400; ADR-0009),
  ADC units by vendor, slice thickness.

## 4. Metrics

Pre-specified in `docs/SAP.md` (frozen at `sap-v1`; current proposals in `docs/EVALUATION.md`).

- **Case level (primary):** AUROC with 95 % patient-clustered bootstrap CI (2,000 replicates);
  AUPRC; sensitivity and specificity at the 90 % and 95 % sensitivity operating points fixed on
  development OOF predictions; calibration intercept, slope, Brier; decision curves.
- **Lesion level:** `picai_eval` AP; PI-CAI ranking score (AUROC + AP)/2; lesion sensitivity at
  fixed false positives per case.
- **Multimodality:** paired ΔAUROC multimodal vs image-only vs clinical-only; PI-RADS 3
  subgroup; by PSA availability; biopsies avoided at matched sensitivity vs the PSAD rule.
- **Gland:** Dice, HD95, Bland–Altman volume agreement.

## 5. Evaluation data

| Set | Role | n (studies) | Positives | Notes |
|---|---|---|---|---|
| PI-CAI folds 0–3 | development, 4-fold CV, OOF model selection and calibration | 1,204 (1,180 patients) | 335 (`DATA.md`) | patient-disjoint official folds |
| **PI-CAI fold 4** | **locked internal test**, evaluated once | 296 | 90 (`DATA.md`) | same three centres as development |
| **Prostate158** | **locked external test**, image-only path, evaluated once | 158 | 102 PCa of any grade + 56 controls per the data article; csPCa label not derivable (ADR-0007) | validates gland segmentation and PI-RADS ≥ 4 lesion detection, not csPCa classification |

## 6. Training data

PI-CAI public dataset (Zenodo 6624726; labels `DIAGNijmegen/picai_labels` @ `ce4a4723`):
1,500 studies / 1,476 patients, three Dutch centres, 2012–2021, Siemens and Philips.
Lesion targets: human-expert delineations binarized at ISUP ≥ 2 (`LABELS.md`). Gland targets:
Bosma22b AI masks (AI-derived, QC'd). Clinical inputs: age and PSA only; leakage columns
dropped by schema (ADR-0004). Preprocessing: `docs/PREPROCESSING.md`. Training recipe:
ADR-0010, `docs/TRAINING.md`.

## 7. Quantitative analyses

All values `PENDING (WS5)`; source column cites the run.

### 7.1 Locked internal test (PI-CAI fold 4)

| Model | AUROC (95 % CI) | AP (95 % CI) | Ranking score | Sens @ 90 % OOF point | Spec @ 90 % OOF point | Source |
|---|---|---|---|---|---|---|
| ProstateDx-MM (multimodal) | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Image-only comparator | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Clinical-only LR (variants fixed in the SAP) | PENDING | — | — | PENDING | PENDING | PENDING |
| PSAD ≥ 0.15 rule | — | — | — | PENDING | PENDING | PENDING |

### 7.2 Multimodality analyses (fold 4)

| Analysis | Estimate (95 % CI) | Source |
|---|---|---|
| ΔAUROC multimodal − image-only | PENDING | PENDING |
| ΔAUROC in PI-RADS 3 subgroup (stratification only) | PENDING | PENDING |
| Biopsies avoided vs PSAD rule at matched sensitivity | PENDING | PENDING |

### 7.3 Calibration and subgroups (fold 4)

Calibration intercept/slope/Brier: `PENDING`. Subgroup forest plot (centre, vendor, age, PSA,
volume): `PENDING`. Figures will be linked from `RESULTS.md`.

### 7.4 Locked external test (Prostate158, image-only)

| Analysis (ADR-0007) | Estimate (95 % CI) | Source |
|---|---|---|
| Gland Dice vs reader-1 whole gland | PENDING | PENDING |
| Gland volume Bland–Altman bias (LoA) | PENDING | PENDING |
| PI-RADS ≥ 4 lesion AP (reader 1) | PENDING | PENDING |
| Inter-reader ceiling (reader 2 vs reader 1) | PENDING | PENDING |
| Case-level AUROC, any-grade PCa with PI-RADS ≥ 4 lesion vs control | PENDING (only if the 102-mask audit gate passes) | PENDING |

These numbers are not comparable to the PI-CAI numbers (different reference standard, lesion
convention and b-value) and are not csPCa validation.

## 8. Ethical considerations

- **Data:** public, de-identified, released for research under CC BY-NC 4.0 (PI-CAI) and with
  sharing prohibited (Prostate158); used within those terms (`LICENSES.md`). No new data
  collection, so no new ethics approval; the source studies' approvals are cited in their
  data descriptors.
- **Harms:** false negatives could delay diagnosis; false positives could lead to unnecessary
  biopsy; automation bias. See the hazard table in `REGULATORY_NOTES.md` §3.
- **Fairness:** no race/ethnicity data; performance in non-Dutch, non-European populations is
  unknown. Subgroup results are reported where the data allow.
- **No comparison with radiologists** is made (routine PI-RADS is used for stratification only,
  per the dataset maintainers).

## 9. Caveats and limitations

- Retrospective, Dutch, two-vendor training data; one external site, one vendor.
- **Partial verification:** MRI-only negatives (PI-RADS ≤ 2, no biopsy) have no follow-up; some
  csPCa may be labelled negative.
- Gland head supervised by AI-derived masks (Bosma22b) that were **not verified by a
  radiologist**. The same masks set the crop centre and, through the gland head's volume, PSA
  density, so PSAD inherits their errors. What stands in for expert review: automated
  plausibility flags on every QC-passed development study (`make qc-auto`) and a review of a
  sample by a non-radiologist limited to questions that need no anatomy
  (`make qc-spotcheck-nonexpert`). The automated flags ran on all 1,203 studies (20 Dec 2026:
  122 flagged) and did **not** flag `11050_1001070`, a mask its maintainers name as faulty. A
  per-slice piece and hole check was added because of that miss and of what the non-expert
  review saw; its rule was fixed before it was run (23 Dec 2026: 155 flagged) and it flags
  that mask. One known case is not a sensitivity estimate. The flags find broken or implausibly sized masks,
  not a well-formed mask in the wrong place. The
  non-expert review of 40 studies is finished (30 Dec 2026, `QC_REVIEW_RECORD.md`): no broken
  images; T2W and ADC did not clearly line up in 20 of the 40, a sample made mostly of flagged
  studies. Neither can show that an outline is on the prostate (ADR-0013). The expert review
  (`make qc-spotcheck-expert`) is not performed.
- Prostate158 has no PSA, so the multimodal path is not externally tested.
- No reader study; human–AI team performance unknown.
- No PI-CAI leaderboard (hidden cohort) evaluation (ADR-0006); published hidden-cohort numbers
  of other systems are not comparable to ours.
- Non-commercial licence on weights.
- **Repeated T2W series:** when a study holds more than one T2W series, which one to read is a
  clinical choice with no header rule. On ProstateX our reader picked the same repeat as PI-CAI's
  curated data in 32 of 54 such studies (conformance run, code `a90a9bc`; ADR-0012). The service
  flags these studies (`REPEATED_T2W`) so a person confirms the series.

## 10. How to reproduce

`PENDING (WS5)`: one documented command from the `sap-v1` commit plus manifests (GATE 5),
with data from Zenodo 6624726 and `picai_labels` @ `ce4a4723`.
