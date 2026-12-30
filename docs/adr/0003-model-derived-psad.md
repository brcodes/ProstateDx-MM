# 0003 — PSA density is derived by the model, not read from the report

- Status: accepted
- Date: 2026-12-17

## Context
Report PSAD is the strongest single clinical variable (AUROC 0.767 on development folds,
n = 850; `docs/DATA.md`), but it is missing for 354 of 1,204 development studies, it correlates
only r = 0.606 with PSA/volume (reporting approximations), and it is not available as a
structured field at inference time.

## Decision
The model segments the gland (head B, supervised by Bosma22b AI masks), computes volume in mL
from the mask and voxel spacing, and computes **PSAD = PSA / volume in-graph**. The primary model
receives only age and PSA from the marksheet. Report PSAD and volume are used only in a
report-based ablation and the clinical-only comparator (`FeatureSet` in
`prostatedx.data.marksheet`).

The gland-volume tolerance for GATE 3 is set in ADR-0014.

## Alternatives considered
- Use report PSAD/volume as inputs: high missingness, not available at deployment.
- Ellipsoid volume from gland mask bounding box: kept as a QC cross-check only.

## Consequences
Gland-mask QC becomes critical (AI masks can fail, e.g. `11050_1001070`). PSAD is available for
every study with a PSA value.
