# 0007 — Prostate158 case-level label

- Status: **proposed** — awaiting B's decision; the SAP (`sap-v1`) fixes it before any unlock
- Date: 2026-12-17

## Context
Prostate158 is the locked external test (ADR-0006). Our primary endpoint is case-level csPCa
(ISUP ≥ 2, ADR-0002). The data article (Data in Brief 2022, PMC9679750) reports:

- 158 patients: 102 with histologically verified prostate cancer and 56 controls.
- Grade groups **only in aggregate**: GGG1 11, GGG2 37, GGG3 24, GGG4 21, GGG5 9 (sum 102, so
  91 patients are GGG ≥ 2 at patient level). **No per-case grade is released.**
- Tumor masks (`t2_tumor_reader1`, `adc_tumor_reader1`, `adc_tumor_reader2`) exist only for
  lesions rated **PI-RADS ≥ 4**.
- DWI is kept at b = 1000 s/mm² only; ADC from the scanner.

So "ISUP ≥ 2" cannot be reconstructed per case. Any case label is a proxy.

## Options
A. **Proxy label: positive = non-empty reader-1 tumor mask** (a PI-RADS ≥ 4 lesion in the
   released annotations). Report the external metric as "detection of annotated PI-RADS ≥ 4,
   histology-linked lesions", not csPCa. Known error modes: GGG1 cancers count as positive if
   annotated; csPCa without a PI-RADS ≥ 4 lesion counts as negative. Positives are counted from
   the files by `make data-facts` and compared with the article's 102 / 91.
B. Ask the authors for per-case grade groups (an external contact; needs B's approval under
   CLAUDE.md rule 13). Would give a true ISUP ≥ 2 label if they share it.
C. Drop the case-level external metric; use Prostate158 only for lesion detection and
   gland/zone segmentation transfer.

## Decision
Pending. Recommended: **A**, pre-specified in the SAP, with B attempted in parallel only if B
approves contacting the authors.

## Consequences
External AUROC under A measures a related but different target; README and RESULTS must say so
and never call it "external csPCa validation".
