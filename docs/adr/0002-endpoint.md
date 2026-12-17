# 0002 — Primary endpoint: case-level csPCa (ISUP ≥ 2)

- Status: accepted
- Date: 2026-12-17

## Context
PI-CAI scores both case-level likelihood (AUROC) and lesion detection (AP); clinical decisions
(biopsy or not) are made per patient-study.

## Decision
Primary endpoint: **case-level `case_csPCa`** (ISUP ≥ 2 = positive), AUROC with bootstrap CI.
Secondary: lesion-level AP from `picai_eval` detection maps and the challenge ranking score
`(AUROC + AP)/2`, calibration, and decision-curve net benefit. Lesion labels binarized at ISUP ≥ 2
consistently across human (2–5), Pooch25 (1) and AI (1) annotation conventions.

## Alternatives considered
- Lesion AP as primary: matches the challenge but is less clinically interpretable.
- ISUP ≥ 3 threshold: non-standard for csPCa in PI-CAI.

## Consequences
The case head (C) is the primary output; the detection map remains required for `picai_eval`,
the Grand Challenge interface, and DICOM SEG output.
