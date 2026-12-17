# 0005 — Official fold 4 (and Prostate158) are locked test sets

- Status: accepted
- Date: 2026-12-17

## Context
Internal test results are only credible if no modelling decision ever saw the test data.

## Decision
Official PI-CAI **fold 4** (296 studies, 296 patients, patient-disjoint from folds 0–3; IDs in
`data_manifests/splits/picai_official_folds.json`) is the internal test. Folds 0–3 are used for
4-fold CV and model selection via out-of-fold predictions. Fold 4 and **Prostate158** can be
accessed only when `PROSTATEDX_UNLOCK_TEST=1` **and** git tag `sap-v1` (the frozen statistical
analysis plan) exist; enforced in `prostatedx.utils.test_lock`. Before unlock, only counts, IDs
and label-blind generic preprocessing QC may touch them. `make data-facts` follows this policy.

## Alternatives considered
- Random hold-out: loses comparability with the official folds.
- Nested CV over all 5 folds: no single untouched test set for a pre-registered evaluation.

## Consequences
Development uses 1,204 studies. The SAP must be written and tagged before any test metric
exists. Final retraining on all 1,500 studies happens only after the locked evaluation.
