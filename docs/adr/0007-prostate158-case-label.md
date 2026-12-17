# 0007 — What Prostate158 can validate, and how

- Status: accepted
- Date: 2026-12-17
- Decided by: B ("clinical-grade use of the data, admissions in writing about its limitations;
  no contacting the authors; nothing hacky")

## Context
Prostate158 is the locked external test (ADR-0006): Charité Berlin, two Siemens 3T scanners,
158 patients, NIfTI, no PSA. Per the data article (Data in Brief 2022, PMC9679750):

- every patient had an MRI followed by biopsy or surgery; 102 have histologically verified
  prostate cancer and 56 are controls;
- grade groups are published **only in aggregate** (GGG1 11, GGG2 37, GGG3 24, GGG4 21, GGG5 9);
  **no per-case grade**;
- cancer masks exist **only for PI-RADS ≥ 4 lesions** (`t2_tumor_reader1`, `adc_tumor_reader1`,
  and a second reader `adc_tumor_reader2`), drawn with histopathology available;
- expert zonal anatomy masks (`t2_anatomy_reader1`: central gland + peripheral zone) exist;
- DWI is kept at b = 1000 s/mm² only; images were resampled and center-cropped by the authors.

Our primary endpoint (ADR-0002) is case-level ISUP ≥ 2. That label **cannot be reconstructed per
case** from the release, and we will not ask the authors for it.

## Decision
Use Prostate158 only for what its reference standard actually supports, each pre-specified in
the SAP before unlock and reported under its own name:

1. **External validation of gland segmentation (head B), primary.** Reference: whole gland =
   union of the reader-1 central-gland and peripheral-zone masks. Metrics: Dice, 95th-percentile
   Hausdorff distance, and gland volume agreement (Bland–Altman, mL), with bootstrap CIs. This
   externally validates the volume half of the model's PSA-density pathway. (PSAD itself cannot be
   validated: no PSA.)
2. **External validation of lesion detection (head A), primary.** Target: *expert-annotated,
   histology-linked PI-RADS ≥ 4 lesions* (reader-1 ADC masks; reader 2 as a secondary reference
   and an inter-reader ceiling). Metrics via `picai_eval`: lesion-level AP and sensitivity at
   pre-specified false positives per case, on the image-only path. Not called "csPCa detection".
3. **Case-level discrimination, secondary and conditional.** Computed only if the Phase 0 audit
   shows exactly **102** cases with a non-empty reader-1 tumor mask (matching the article's 102
   histologically verified cancers, so that the 56 mask-free cases are the biopsy- or
   surgery-verified controls). Target: *any-grade PCa with a PI-RADS ≥ 4 lesion vs. control*,
   reported with that name, never as csPCa. AUROC with bootstrap CI; operating points fixed on
   PI-CAI. If the count differs, no case-level external metric is reported, and the README says
   why.

Not done: inventing per-case grades, thresholding detection maps on Prostate158, recalibrating
on it, or comparing its numbers head-to-head with PI-CAI fold 4.

## Alternatives considered
- Treat any non-empty mask as csPCa: mislabels GGG1 cancers (11 patients) and is not supported.
- Ask the authors for per-case grades: declined by B.
- Drop Prostate158 entirely: wastes a genuinely independent site for segmentation and detection.

## Consequences
- The multimodal (PSA) benefit is evidenced only on fold 4; Prostate158 tests site and scanner
  transfer of the image pathway.
- Limitations to state in `RESULTS.md`, the model card and README: n = 158 single-center
  (wide CIs); reference standard limited to PI-RADS ≥ 4 lesions (PI-RADS ≤ 3 cancers are not
  annotated, so lesion sensitivity is measured against visible lesions only); grade mix includes
  GGG1; b = 1000 DWI vs. higher-b HBV in PI-CAI (input-shift handling decided in P2 and fixed in
  the SAP); images pre-cropped by the authors; data cannot be redistributed.
