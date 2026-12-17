# 0004 — Leakage-trap exclusions in the marksheet

- Status: accepted
- Date: 2026-12-17

## Context
Several marksheet columns encode the label or allow shortcut learning.

## Decision
Never pass to feature code: `histopath_type` (missing ⇒ no biopsy ⇒ negative; on development
folds 384 of 1,204 are missing), `lesion_PIRADS` (stratification only; maintainers forbid using
routine PI-RADS to benchmark AI), `lesion_GS`, `lesion_ISUP`, `case_ISUP` (the label itself),
`mri_date` (temporal shortcut), `center` (site shortcut). Enforced by `feature_frame` /
`assert_no_leakage` in `prostatedx.data.marksheet`, unit-tested for every column and feature set.
Any new marksheet column fails schema validation until classified.

## Alternatives considered
Center as a covariate for domain adaptation: rejected for inputs; used only for
leave-one-center-out analysis and stratified reporting.

## Consequences
Clinical inputs are limited to age, PSA and model-derived volume/PSAD.
