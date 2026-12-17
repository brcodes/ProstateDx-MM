# 0001 — Dataset and benchmark: PI-CAI public data, official folds, public baselines

- Status: accepted; evaluation part superseded by 0006
- Date: 2026-12-17

## Context
We need a public prostate bpMRI dataset with histology-backed csPCa labels and clinical
variables (PSA, age), an established evaluation protocol, and an independent test.

## Decision
Train and evaluate on the **PI-CAI Public Training and Development Dataset** (1,500 studies,
1,476 patients, 3 Dutch centers) with labels from `picai_labels` pinned at `ce4a4723`, the
**official `picai_baseline` 5-fold split** (pinned at `2f31d8e7`), and `picai_eval` metrics.
Compare against the **public-data baselines**, never against the private-data PI-CAI ensemble or
against radiologists. Independent tests: the PI-CAI hidden testing cohort (one submission, if
access is granted) and Prostate158 as a locked image-only fallback.

## Alternatives considered
- ProstateX alone: smaller, overlaps PI-CAI (328 cases), no histology for all cases.
- Mixing ProstateX into training: discouraged by the maintainers (duplicate patients).

## Consequences
CC BY-NC 4.0 propagates to weights (see `docs/LICENSES.md`). Partial verification bias: some
negatives are MRI-only (PI-RADS ≤ 2, no biopsy); reported as a limitation.
